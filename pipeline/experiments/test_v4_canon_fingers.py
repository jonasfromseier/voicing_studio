#!/usr/bin/env python3
"""
Visual test of Canonical Fretboard Finger-Tip Segmentation!
In the rectified (fret 0..14) x (string E6..e1) image:
- Subtract empty dark fretboard wood (temporal 20th-percentile background across video!)
- Every finger entering from bottom (e1) ends at a crisp fingertip apex (fret, string)!
- Every thumb entering from top (E6) ends at a crisp thumb pad (fret, E6)!
- Inter-finger shadow creases separate individual fingers I, M, R, P!
"""
import math, sys
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from test_v3_fret_and_fingers import fit_fretboard_quad_2d

SCRATCH = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "6352e34d-938d-43dc-90a3-c72468b85dce/scratch"
)


def extract_canonical_fingers(w_cur: np.ndarray, bg_canon: np.ndarray, u_max: float = 0.58):
    """
    Given a rectified fretboard image w_cur (CH x CW x 3) and empty fretboard bg_canon (CH x CW x 3),
    where x in [0..CW] maps to u in [0..u_max] and y in [0..CH] maps to v in [0..1] (E6=top, e1=bottom):
    Returns:
      - fingers: list of dicts {role: 'T'|'I'|'M'|'R'|'P', fret, string, x, y, conf}
      - fg_vis: normalized foreground finger-contact map (CH x CW)
    """
    CH, CW = w_cur.shape[:2]
    g_cur = cv2.cvtColor(w_cur, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g_bg = cv2.cvtColor(bg_canon, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Fingers are warmer/brighter than dark rosewood/ebony fretboard
    diff_l = np.maximum(0.0, g_cur - g_bg)
    diff_c = np.linalg.norm(w_cur.astype(np.float32) - bg_canon.astype(np.float32), axis=2)
    # Suppress metallic fret-wire jitter (thin vertical lines) with horizontal opening or median
    fg = 0.65 * diff_l + 0.35 * diff_c
    fg = cv2.GaussianBlur(fg, (5, 5), 0)

    # Restrict strictly to playable frets f = 0.4 .. 12.5 (u in [0.023 .. 0.515])
    x_lo = int(0.023 / u_max * CW)
    x_hi = int(0.515 / u_max * CW)

    # Adaptive threshold: background noise floor vs real finger pixels
    sub_fg = fg[:, x_lo:x_hi]
    noise_med = float(np.percentile(sub_fg, 35))
    peak_fg = float(np.percentile(sub_fg, 98))
    if peak_fg - noise_med < 16.0:
        return [], np.zeros((CH, CW), dtype=np.float32)

    thr = noise_med + 0.34 * (peak_fg - noise_med)
    mask = (fg > thr).astype(np.uint8)
    mask[:, :x_lo] = 0
    mask[:, x_hi:] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    # Keep only the main hand cluster along x (within +-0.14 in u of the hand's strongest x-window!)
    col_mass = mask.sum(axis=0).astype(np.float32)
    win = max(21, int(CW * 0.18))
    conv = np.convolve(col_mass, np.ones(win, dtype=np.float32), mode="same")
    hc_x = int(np.argmax(conv))
    span_px = int(CW * 0.22)
    mask[:, :max(0, hc_x - span_px)] = 0
    mask[:, min(CW, hc_x + span_px):] = 0

    def x_to_fret(x_px):
        u = (x_px / CW) * u_max
        return float(-12.0 * math.log2(max(0.18, 1.0 - u)))

    def y_to_str(y_px):
        v = y_px / CH
        return float((v - 0.10) / 0.80 * 5.0)

    fingers = []

    # 1. THUMB OVER TOP EDGE (v in [0..0.32], connected to top edge y=0..4!)
    top_strip = mask[:int(CH * 0.38), :]
    # Connected components touching the very top (y <= 3)
    n_cc, labels, stats, cents = cv2.connectedComponentsWithStats(mask)
    # Check if any foreground blob touches the TOP border (thumb wrapped over!)
    # Even if thumb touches the fingers below, check top-row columns where mask[0:4, x] is active!
    top_cols = np.where(mask[:4, :].mean(axis=0) > 0.5)[0]
    if len(top_cols) >= 6:
        # Find the lowest-fret (closest to nut, i.e. smallest x) contiguous top-edge segment = THUMB!
        # Wait: thumb is on the nut side (low fret) or wrapping over the lowest fret!
        splits = np.where(np.diff(top_cols) > 4)[0] + 1
        segs = np.split(top_cols, splits)
        segs = [s for s in segs if len(s) >= 5]
        if segs:
            # Pick segment closest to the nut (leftmost in u = lowest fret!)
            t_seg = segs[0]
            tx = float(np.mean(t_seg))
            # Thumb pad reaches down from y=0 into low E6 (y ~ 0.12*CH)
            ty = float(min(CH * 0.22, np.mean(np.where(mask[:int(CH * 0.35), int(tx)] > 0)[0]) if np.any(mask[:int(CH * 0.35), int(tx)]) else CH * 0.10))
            fingers.append({
                "role": "T",
                "fret": round(x_to_fret(tx), 2),
                "string": round(max(0.0, y_to_str(ty)), 2),
                "x": tx, "y": ty, "conf": 0.9,
            })

    # 2. FOUR FRETTING FINGERS ENTERING FROM BOTTOM (e1 side, reaching UP onto strings!)
    # For each column x where finger pixels exist from the bottom half:
    # Find the TOPMOST finger pixel y_apex(x) reached from the bottom + inter-finger crease map!
    # Inter-finger creases have LOWER brightness (darker shadow lines between adjacent fingers)!
    # Combine: (a) how high the finger reaches (smaller y_apex) AND (b) local brightness ridge across x!
    bot_profile = np.full(CW, float(CH), dtype=np.float32)
    col_bright = np.zeros(CW, dtype=np.float32)
    for x in range(max(x_lo, hc_x - span_px), min(x_hi, hc_x + span_px)):
        # Trace upward from bottom (y = CH-1) to find finger silhouette entering from bottom
        col_m = mask[:, x]
        if col_m[int(CH * 0.45):].sum() < 4:
            continue
        ys_on = np.where(col_m > 0)[0]
        if len(ys_on) > 0:
            # Topmost active pixel of this finger column
            y_top = int(ys_on[0])
            bot_profile[x] = float(y_top)
            # Local fingertip brightness ridge (skin brighter in center of finger, darker in crease!)
            ya_c = max(0, y_top)
            yb_c = min(CH, y_top + int(CH * 0.35))
            col_bright[x] = float(fg[ya_c:yb_c, x].mean())

    # Smooth finger-height + brightness profile to locate distinct individual finger domes!
    height_sig = np.maximum(0.0, (CH - bot_profile) / CH)  # 0..1 (higher = reaches closer to E6!)
    b_norm = col_bright / (col_bright.max() + 1e-6)
    finger_score = cv2.GaussianBlur((0.55 * height_sig + 0.45 * b_norm).reshape(1, -1), (0, 0), 3.0)[0]

    # Find local maxima separated by at least ~0.65 of a fret width (~11 px)!
    min_sep = max(10, int(CW * 0.032))
    peaks = []
    for x in range(max(x_lo + 3, hc_x - span_px), min(x_hi - 3, hc_x + span_px)):
        if finger_score[x] < 0.25:
            continue
        lo_n, hi_n = max(0, x - min_sep), min(CW, x + min_sep + 1)
        if finger_score[x] >= finger_score[lo_n:hi_n].max() - 1e-6:
            if not peaks or (x - peaks[-1][0]) >= min_sep:
                # Fingertip contact point is slightly below y_top (center of the fingertip pad!)
                y_tip = min(CH - 4.0, bot_profile[x] + CH * 0.11)
                peaks.append((x, y_tip, float(finger_score[x])))

    # Sort peaks by fret ascending (nut -> body) = natural left-hand order: I, M, R, P!
    peaks.sort(key=lambda p: p[0])
    # Keep top 4 strongest if more than 4
    if len(peaks) > 4:
        peaks = sorted(sorted(peaks, key=lambda p: -p[2])[:4], key=lambda p: p[0])

    roles = ["I", "M", "R", "P"]
    for idx_p, (px, py, psc) in enumerate(peaks):
        # Skip if identical to thumb at top edge
        if fingers and fingers[0]["role"] == "T" and abs(px - fingers[0]["x"]) < 8 and py < CH * 0.22:
            continue
        role = roles[min(3, idx_p)]
        fingers.append({
            "role": role,
            "fret": round(x_to_fret(px), 2),
            "string": round(max(0.0, min(5.0, y_to_str(py))), 2),
            "x": float(px), "y": float(py), "conf": round(psc, 2),
        })

    fg_vis = np.clip((fg - noise_med) / (peak_fg - noise_med + 1e-6), 0.0, 1.0)
    return fingers, fg_vis


def main():
    TESTS = [
        ("tom",      "/home/antigravity/video2/media/pip_ai_sharp.mp4",
         [10.0, 20.0, 25.3, 27.0, 43.0, 47.5, 51.5, 55.0],
         dict(neck_angle_range=(-14, 6), slant_range_deg=(0, 18), scale_px_range=(320, 640), nut_x_range=(0.58, 1.38), bright_nut=False)),
        ("couper",   "/home/antigravity/clip5/media/pip_ai_sharp.mp4",
         [1.0, 5.0, 15.0, 25.0, 45.5, 48.0, 55.0, 70.0],
         dict(neck_angle_range=(-14, -5), slant_range_deg=(-6, 4), scale_px_range=(280, 345), nut_x_range=(0.60, 0.70), bright_nut=False)),
        ("margaret", "/home/antigravity/media/pip_ai_sharp.mp4",
         [58.0, 72.0, 80.0, 132.0, 145.0, 152.0, 159.0, 166.0],
         dict(neck_angle_range=(-32, -14), slant_range_deg=(-28, -14), scale_px_range=(290, 540), nut_x_range=(0.55, 1.35), bright_nut=False)),
        ("lounge",   "/home/antigravity/video3/media/pip_ai_sharp.mp4",
         [8.0, 16.0, 24.0, 30.0, 46.0, 50.0, 62.5, 67.5],
         dict(neck_angle_range=(6, 32), slant_range_deg=(-4, 14), scale_px_range=(310, 490), nut_x_range=(0.54, 0.90), bright_nut=True, reject_headstock_pegs=True)),
    ]

    COLORS = {"T": (0,140,255), "I": (50,255,50), "M": (255,255,0), "R": (255,80,255), "P": (80,190,255)}
    ST_NM = ["E", "A", "D", "G", "B", "e"]

    for name, vpath, times, cfg in TESTS:
        cap = cv2.VideoCapture(vpath)
        # Sample 24 evenly spaced frames to build a super clean empty fretboard background!
        dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / max(1.0, cap.get(cv2.CAP_PROP_FPS))
        CW, CH = 360, 76
        u_max = 0.58
        M_sc = np.array([[CW / u_max, 0, 0], [0, CH / 1.0, 0], [0, 0, 1]], dtype=np.float64)

        # Fit test frames + background sample frames
        bg_warps = []
        quads_all = []
        for t_bg in np.linspace(1.0, max(2.0, dur - 1.0), 28):
            cap.set(cv2.CAP_PROP_POS_MSEC, t_bg * 1000.0)
            ok, fr = cap.read()
            if not ok or fr is None or fr.mean() < 10:
                continue
            fb = fit_fretboard_quad_2d(fr, **cfg)
            quads_all.append(fb["quad"])
            w = cv2.warpPerspective(fr, M_sc @ fb["H_i2c"], (CW, CH))
            bg_warps.append(w)

        med_quad_couper = None
        if name == "couper" and quads_all:
            med_quad_couper = np.median(np.stack(quads_all, axis=0), axis=0).astype(np.float32)
            src_c = np.array([[0.0, 0.0], [0.0, 1.0], [0.5, 0.0], [0.5, 1.0]], dtype=np.float32)
            Hc_m = cv2.getPerspectiveTransform(src_c, med_quad_couper)
            Hi_m = cv2.getPerspectiveTransform(med_quad_couper, src_c)
            # Re-warp bg cleanly with exact locked quad
            bg_warps = []
            for t_bg in np.linspace(1.0, max(2.0, dur - 1.0), 28):
                cap.set(cv2.CAP_PROP_POS_MSEC, t_bg * 1000.0)
                ok, fr = cap.read()
                if ok and fr is not None:
                    bg_warps.append(cv2.warpPerspective(fr, M_sc @ Hi_m, (CW, CH)))

        bg_canon = np.percentile(np.stack(bg_warps, axis=0), 20, axis=0).astype(np.uint8)

        rows_out = []
        for pt in times:
            cap.set(cv2.CAP_PROP_POS_MSEC, pt * 1000.0)
            ok, fr = cap.read()
            if not ok or fr is None:
                continue
            fb = fit_fretboard_quad_2d(fr, **cfg)
            if med_quad_couper is not None:
                fb["H_c2i"] = Hc_m; fb["H_i2c"] = Hi_m

            w_cur = cv2.warpPerspective(fr, M_sc @ fb["H_i2c"], (CW, CH))
            fingers, fg_vis = extract_canonical_fingers(w_cur, bg_canon, u_max=u_max)

            # Draw canonical fretboard view (top) + foreground heatmap (bottom) + projected points on real frame (left)!
            w_draw = w_cur.copy()
            for s in range(6):
                ys = int(round((0.10 + 0.80 * s / 5.0) * CH))
                cv2.line(w_draw, (0, ys), (CW, ys), (40, 140, 40), 1)
            for fn in range(15):
                xf = int(round((1.0 - 2.0 ** (-fn / 12.0)) / u_max * CW))
                if 0 <= xf < CW:
                    col = (0,0,255) if fn == 0 else ((0,255,255) if fn in (3,5,7,9,12) else (255,200,0))
                    cv2.line(w_draw, (xf, 0), (xf, CH), col, 2 if fn == 0 else 1)

            vis_im = fr.copy()
            Hc = fb["H_c2i"]
            for fn in range(15):
                u = 1.0 - 2.0 ** (-fn / 12.0)
                pT = Hc @ np.array([u, 0.0, 1.0]); pT /= pT[2]
                pB = Hc @ np.array([u, 1.0, 1.0]); pB /= pB[2]
                col = (0,0,255) if fn == 0 else ((0,255,255) if fn in (3,5,7,9,12) else (255,200,0))
                cv2.line(vis_im, (int(pT[0]), int(pT[1])), (int(pB[0]), int(pB[1])), col, 2 if fn == 0 else 1, cv2.LINE_AA)

            f_txts = []
            for fg_d in fingers:
                col = COLORS[fg_d["role"]]
                cv2.circle(w_draw, (int(fg_d["x"]), int(fg_d["y"])), 5, col, -1)
                cv2.putText(w_draw, fg_d["role"], (int(fg_d["x"]) + 4, int(fg_d["y"]) - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.40, col, 1, cv2.LINE_AA)
                # Project back to original video frame!
                u_f = (fg_d["x"] / CW) * u_max
                v_f = fg_d["y"] / CH
                p_im = Hc @ np.array([u_f, v_f, 1.0]); p_im /= p_im[2]
                cv2.circle(vis_im, (int(p_im[0]), int(p_im[1])), 5, col, -1)
                cv2.putText(vis_im, fg_d["role"], (int(p_im[0]) + 5, int(p_im[1]) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
                sn = ST_NM[max(0, min(5, int(round(fg_d["string"]))))]
                f_txts.append(f"{fg_d['role']}:{sn}{int(round(fg_d['fret']))}")

            hm = cv2.applyColorMap((fg_vis * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
            right_panel = np.vstack([w_draw, hm])  # 152 x 360
            left_panel = cv2.resize(vis_im, (270, 152))
            row = np.hstack([left_panel, right_panel])
            # Add header bar
            hdr = np.full((24, row.shape[1], 3), (14, 18, 24), dtype=np.uint8)
            cv2.putText(hdr, f"t={pt:4.1f}s | {' '.join(f_txts) if f_txts else 'no fingers'}", (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (130, 255, 170), 1, cv2.LINE_AA)
            rows_out.append(np.vstack([hdr, row]))

        cap.release()
        out = SCRATCH / f"v4_canon_fingers_{name}.jpg"
        cv2.imwrite(str(out), np.vstack(rows_out))
        print(f"Saved {out}", flush=True)


if __name__ == "__main__":
    main()
