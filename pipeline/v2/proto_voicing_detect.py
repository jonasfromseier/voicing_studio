"""Prototype test of 3D MediaPipe HandLandmarker + Isolated Guitar Audio CQT Bayesian Fusion
quantized to the musical boom-chik (8th / 16th) grid on sk1 (Margaret #1, 0:57-1:24) and tom1!
"""
import os

import json, math, os, sys
import cv2
import numpy as np
import librosa
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rebuild_fullneck_ai import uOf, pl, H_from_row, apply_H_pts

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")) + "/"
MODEL = "/tmp/hand_landmarker.task"

# Standard guitar tuning: string 0 = low E6 (top of neck in camera view, v=0!), string 5 = high E1 (bottom, v=1!)
# WAIT: Let's verify string 0 vs string 5 orientation on Margaret & Tom!
# On Margaret & Tom, nut is on RIGHT (x~750-850), headstock on RIGHT, camera faces player ->
# TOP edge of fretboard (v=0, smaller y) is LOW E6 (bass string, where thumb wraps over the top!)
# BOTTOM edge of fretboard (v=1, larger y) is HIGH E1 (treble string!)
OPEN_MIDI = [40, 45, 50, 55, 59, 64]  # E2, A2, D3, G3, B3, E4 (strings 6,5,4,3,2,1 -> v=0.08..0.92)
STR_NAMES = ["E6", "A5", "D4", "G3", "B2", "e1"]
STR_V = np.linspace(0.08, 0.92, 6)    # exact string v-coordinates across fretboard [0..1]
NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

FINGER_TIPS = [(4, "T", (255, 160, 70)), (8, "1", (90, 255, 130)), (12, "2", (90, 210, 255)), (16, "3", (255, 110, 230)), (20, "4", (255, 230, 80))]
HAND_CONNS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),(0,17),
]


def u_to_fret(u):
    # u = 1 - 2^(-f/12)  =>  f = -12 * log2(1 - u)
    if u <= 0.0:
        return 0.0
    if u >= 0.92:
        return 22.0
    return -12.0 * math.log2(max(1e-4, 1.0 - u))


def xy_to_uv(pts_xy, H_inv, wN, w12):
    """Map canonical image (x, y) -> continuous (fret_float, string_v_0to1)."""
    pts = np.asarray(pts_xy, dtype=np.float64).reshape(-1, 1, 2)
    plane = cv2.perspectiveTransform(pts, H_inv).reshape(-1, 2)
    out = []
    for u, y_p in plane:
        # From pl(u, v): y_p = (v - 0.5) * (wN + (w12 - wN) * (u / 0.5))
        width_u = wN + (w12 - wN) * (u / 0.5)
        v = 0.5 + y_p / max(1e-4, width_u)
        f = u_to_fret(u)
        out.append((f, v, u))
    return out


def make_landmarker():
    opts = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.22,
        min_hand_presence_confidence=0.22,
        min_tracking_confidence=0.22,
    )
    return mp_vision.HandLandmarker.create_from_options(opts)


def detect_hand_smart(detector, bgr, hand_bbox=None):
    """Run MediaPipe 3D HandLandmarker on tight hand crop (much higher recall & accuracy than full 960x540!),
    falling back to full frame if needed. Returns (lm_px [21,3] in 960x540 + z, world_lm [21,3], score) or None."""
    H_img, W_img = bgr.shape[:2]
    attempts = []
    if hand_bbox is not None:
        x0, y0, x1, y1 = hand_bbox
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        side = int(max(x1 - x0, y1 - y0) * 1.45)
        side = max(240, min(540, side))
        xa = max(0, min(W_img - side, int(cx - side / 2)))
        ya = max(0, min(H_img - side, int(cy - side / 2)))
        attempts.append((xa, ya, min(W_img, xa + side), min(H_img, ya + side)))
    attempts.append((0, 0, W_img, H_img))

    for xa, ya, xb, yb in attempts:
        crop = bgr[ya:yb, xa:xb]
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        mp_im = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = detector.detect(mp_im)
        if res.hand_landmarks and len(res.hand_landmarks) > 0:
            lms = res.hand_landmarks[0]
            wlms = res.hand_world_landmarks[0]
            ch, cw = crop.shape[:2]
            pts = np.array([[xa + lm.x * cw, ya + lm.y * ch, lm.z] for lm in lms], dtype=np.float64)
            wpts = np.array([[lm.x, lm.y, lm.z] for lm in wlms], dtype=np.float64)
            score = float(res.handedness[0][0].score) if res.handedness else 0.8
            return pts, wpts, score
    return None


def decode_hand_bbox(polys):
    if not polys or polys == 0:
        return None
    xs, ys = [], []
    for d in polys:
        x, y = d[0], d[1]
        xs.append(x); ys.append(y)
        for i in range(2, len(d), 2):
            x += d[i]; y += d[i + 1]
            xs.append(x); ys.append(y)
    return (min(xs), min(ys), max(xs), max(ys))


def analyze_audio_grid(audio_path, beats):
    """Estimate tape tuning offset and compute harmonic-subtracted MIDI pitch probabilities [38..84] per beat."""
    y, sr = librosa.load(audio_path, sr=22050, mono=True)
    tuning = float(librosa.estimate_tuning(y=y, sr=sr, bins_per_octave=36))
    print(f"  Audio {os.path.basename(audio_path)}: sr={sr}, dur={len(y)/sr:.2f}s, tuning={tuning*100:+.1f} cents", flush=True)

    # High-res CQT: 3 bins per semitone from MIDI 36 (C2) to MIDI 84 (C6)
    fmin = librosa.midi_to_hz(36) * (2.0 ** (tuning / 12.0))
    hop = 256
    C = np.abs(librosa.cqt(y, sr=sr, hop_length=hop, fmin=fmin, n_bins=49 * 3, bins_per_octave=36))
    # Collapse 3 bins/semitone via max around center bin -> [49, T] for MIDI 36..84
    C_semi = np.zeros((49, C.shape[1]), dtype=np.float32)
    for m in range(49):
        b0 = max(0, 3 * m - 1)
        b1 = min(C.shape[0], 3 * m + 2)
        C_semi[m] = np.max(C[b0:b1], axis=0)
    times = librosa.frames_to_time(np.arange(C.shape[1]), sr=sr, hop_length=hop)

    # Iterative harmonic-overtone suppression per beat slot
    # Guitar strings produce strong 2nd (+12st), 3rd (+19st), 4th (+24st) harmonics
    HARM_OFFSETS = [(12, 0.52), (19, 0.28), (24, 0.16), (28, 0.08)]

    slot_specs = []
    for bt in beats:
        t0, t1 = bt["t"], bt["end"]
        # Focus right after pluck attack: [t0 + 0.015, min(t1, t0 + 0.18)]
        idx = np.where((times >= t0 + 0.012) & (times <= min(t1, t0 + 0.19)))[0]
        if len(idx) == 0:
            idx = [int(np.argmin(np.abs(times - (t0 + 0.05))))]
        spec = np.percentile(C_semi[:, idx], 75, axis=1).astype(np.float64)
        # Background noise floor removal
        spec = np.maximum(0.0, spec - np.percentile(spec, 30))
        # Greedy harmonic subtraction from lowest strong fundamental upwards
        salience = np.zeros_like(spec)
        rem = spec.copy()
        for m in range(49):
            e = rem[m]
            if e <= 0:
                continue
            # Fundamental confirmation: boost slightly if 2nd harmonic is also present
            h2 = rem[m + 12] if m + 12 < 49 else 0.0
            salience[m] = e + 0.20 * min(e, h2)
            for off, ratio in HARM_OFFSETS:
                if m + off < 49:
                    rem[m + off] = max(0.0, rem[m + off] - e * ratio)
        # Normalize to [0..1]
        mx = float(np.max(salience))
        if mx > 1e-6:
            salience /= mx
        slot_specs.append(salience)
    return tuning, slot_specs


def main():
    raw = open(REPO + "data/recordings.js").read()
    recs = json.loads(raw[raw.index("["):raw.rindex("]") + 1])

    # Test on sk1 (Margaret #1, clip 0: t0=57.0..84.76)
    rec = recs[1]
    clip = rec["hdClips"][0]
    bt = rec["boardTracks"]
    wN, w12 = bt["wNut"], bt["w12"]
    H = H_from_row(clip["aiCanonPose"], wN, w12)
    H_inv = np.linalg.inv(H)

    # Collect boom-chik beats inside sk1 [t0+0.3 .. t1-0.3]
    beats = []
    for meas in rec["measures"]:
        for b in meas["beats"]:
            if b["t"] >= clip["t0"] + 0.3 and b["t"] <= clip["t1"] - 0.3:
                beats.append({**b, "meas": meas["num"]})
    print(f"sk1 has {len(beats)} boom-chik beats in [{clip['t0']}..{clip['t1']}]")

    tuning, slot_specs = analyze_audio_grid(REPO + rec["audio"]["guitar"], beats)

    cap = cv2.VideoCapture(REPO + clip["aiSrc"].split("?")[0])
    hdata = json.load(open(REPO + "data/hands/sk1_ai.json"))
    detector = make_landmarker()

    # Run detection across all beat frames of sk1!
    det_ok = 0
    beat_results = []
    for bi, b in enumerate(beats):
        t_mid = b["t"] + 0.05  # right on attack/planted position!
        fi = int(round((t_mid - clip["t0"]) * clip["fps"]))
        fi = max(0, min(len(hdata["f"]) - 1, fi))
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read()
        if not ok:
            continue
        bbox = decode_hand_bbox(hdata["f"][fi])
        det = detect_hand_smart(detector, fr, bbox)
        if det is not None:
            det_ok += 1
        beat_results.append((bi, b, fi, fr, det, slot_specs[bi]))
    cap.release()
    print(f"MediaPipe 3D HandLandmarker recall on sk1 beats: {det_ok}/{len(beats)} ({100*det_ok/len(beats):.1f}%)")

    # Visualize 8 consecutive beats (e.g. beats 16..23) showing 3D skeleton + fused probability dots!
    tiles = []
    for bi, b, fi, fr, det, sal in beat_results[16:24]:
        left = fr.copy()
        right = fr.copy()
        role = b["role"]

        # Visual evidence grid [6 strings x 18 frets (0..17)]
        vis_p = np.zeros((6, 18), dtype=np.float64)
        vis_finger = [["" for _ in range(18)] for _ in range(6)]

        if det is not None:
            pts, wpts, sc = det
            # Draw 3D skeleton on left
            for i0, i1 in HAND_CONNS:
                p0 = (int(pts[i0, 0]), int(pts[i0, 1]))
                p1 = (int(pts[i1, 0]), int(pts[i1, 1]))
                cv2.line(left, p0, p1, (220, 220, 220), 2, cv2.LINE_AA)
            uvs = xy_to_uv(pts[:, :2], H_inv, wN, w12)
            # Draw fingertips & map to (string, fret)
            for idx, fname, col in FINGER_TIPS:
                fx, fy = int(pts[idx, 0]), int(pts[idx, 1])
                cv2.circle(left, (fx, fy), 6, col, -1, cv2.LINE_AA)
                cv2.putText(left, fname, (fx - 4, fy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 2, cv2.LINE_AA)

                fret_c, v_c, _ = uvs[idx]
                # A finger pressing fret F sits in bay [F - 0.95 .. F - 0.02] (center around F - 0.38)
                # So candidate fret F ≈ fret_c + 0.35
                for f_int in range(1, 18):
                    # Distance in fret bays from ideal pressing spot (f_int - 0.35)
                    df = abs(fret_c - (f_int - 0.35))
                    if df > 0.95:
                        continue
                    for s in range(6):
                        # Thumb mostly frets strings 0 (E6) or 1 (A5) from top!
                        if fname == "T" and s > 1:
                            continue
                        dv = abs(v_c - STR_V[s])
                        if dv > 0.24:
                            continue
                        # Gaussian visual likelihood
                        p_v = math.exp(-0.5 * (df / 0.42) ** 2 - 0.5 * (dv / 0.11) ** 2)
                        if p_v > vis_p[s, f_int]:
                            vis_p[s, f_int] = p_v
                            vis_finger[s][f_int] = fname

            # Check open strings (fret 0): available if no strong finger blocks that string higher up
            for s in range(6):
                max_fretted = float(np.max(vis_p[s, 1:]))
                vis_p[s, 0] = max(0.05, 0.70 * (1.0 - max_fretted))

        # Audio evidence + Role prior -> Joint Posterior!
        role_str_w = np.array([1.0, 1.0, 0.85, 0.35, 0.20, 0.15]) if role == "boom" else np.array([0.45, 0.85, 1.0, 1.0, 1.0, 0.95])
        joint = np.zeros((6, 18), dtype=np.float64)
        for s in range(6):
            for f_int in range(18):
                midi = OPEN_MIDI[s] + f_int
                aud = float(sal[midi - 36]) if 36 <= midi <= 84 else 0.0
                # Fusion: visual proximity boosted strongly by matching audio pitch!
                if f_int == 0:
                    # Open string needs strong audio evidence + visually unblocked
                    p = (aud ** 1.1) * vis_p[s, 0] * role_str_w[s] * 0.90
                else:
                    # Fretted note: vision + audio synergy!
                    # High if BOTH vision & audio agree; moderate if strong vision alone (planted/muted finger!)
                    p = vis_p[s, f_int] * (0.32 + 0.68 * (aud ** 0.75)) * (0.55 + 0.45 * role_str_w[s])
                joint[s, f_int] = min(0.99, p)

        # Keep at most 1 best fret per string (highest posterior)
        notes_found = []
        for s in range(6):
            best_f = int(np.argmax(joint[s]))
            p = float(joint[s, best_f])
            if p < 0.22:
                continue
            # Draw glowing probability intensity dot on `right` at exact fretboard position!
            u_dot = 0.0 if best_f == 0 else 0.5 * (float(uOf(best_f - 1)) + float(uOf(best_f))) if best_f <= 1 else float(uOf(best_f - 0.32))
            pt = apply_H_pts(H, np.float32([pl(u_dot, STR_V[s], wN, w12)]))[0]
            px, py = int(round(pt[0])), int(round(pt[1]))
            rad = int(round(5 + 9 * p))
            # Color: boom=warm gold/orange, chik=electric cyan/emerald; opacity scales with p!
            col = (60, 195, 255) if role == "boom" else (110, 255, 170)
            ov = right.copy()
            cv2.circle(ov, (px, py), rad + 5, col, -1, cv2.LINE_AA)
            right = cv2.addWeighted(ov, 0.28 * p, right, 1.0 - 0.28 * p, 0)
            ov2 = right.copy()
            if best_f == 0:
                cv2.circle(ov2, (px, py), rad, col, 2, cv2.LINE_AA)
            else:
                cv2.circle(ov2, (px, py), rad, col, -1, cv2.LINE_AA)
            right = cv2.addWeighted(ov2, min(0.95, 0.25 + 0.75 * p), right, max(0.05, 0.75 - 0.75 * p), 0)
            lbl = "O" if best_f == 0 else (vis_finger[s][best_f] or str(best_f))
            if p >= 0.40:
                cv2.putText(right, lbl, (px - 4, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (10, 10, 10), 2, cv2.LINE_AA)
            midi = OPEN_MIDI[s] + best_f
            notes_found.append(f"{STR_NAMES[s]}:f{best_f}({NOTE_NAMES[midi%12]},{int(p*100)}%)")

        # Crop tightly around fretboard + hand (y=120..440, x=140..920)
        cL = cv2.resize(left[120:440, 140:920], (480, 197), interpolation=cv2.INTER_AREA)
        cR = cv2.resize(right[120:440, 140:920], (480, 197), interpolation=cv2.INTER_AREA)
        hdr = f"M{b['meas']} {b['sub']} ({role.upper()}) t={b['t']:.2f}s | " + " ".join(notes_found[:4])
        cv2.putText(cL, f"3D Hand Skeleton (f={fi})", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0,255,255), 1, cv2.LINE_AA)
        cv2.putText(cR, hdr[:64], (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120,255,170) if role=="chik" else (80,200,255), 1, cv2.LINE_AA)
        tiles.append(np.hstack([cL, cR]))

    out_p = "/tmp/proto_voicing_sk1.jpg"
    cv2.imwrite(out_p, np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("Saved", out_p)


if __name__ == "__main__":
    main()
