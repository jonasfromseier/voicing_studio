#!/usr/bin/env python3
"""
Deterministic 25 fps Keyframe-Anchored Tapered Fretboard Tracker (30 s Lab, Margaret Set 1).

1. Loads user's 8 confirmed reference keyframes from /home/antigravity/lab_m1_30s/fret_labels.json
   and maps them through the physical tapered fretboard model (W_NUT=0.0670, W_12=0.0830).
2. Propagates the rigid 4-DOF guitar similarity transform (headstock + unoccluded fretboard +
   static upper bout, with skin/highlights/timestamp masked out) interval-by-interval forward and
   backward with Brownian-bridge endpoint closure.
3. Outputs:
   - /home/antigravity/lab_m1_30s/board_tracks.json (750 frames @ 25 fps)
   - /home/antigravity/lab_m1_30s/vision_tracks.json (300 samples @ 10 fps, tapered remap upper-65% hand span)
   - scratch/lab_30s_frets_audit_v4.jpg & scratch/lab_30s_frets_audit.jpg (16 non-keyframe panels)
"""
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

LAB = Path("/home/antigravity/lab_m1_30s")
SCRATCH = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "6352e34d-938d-43dc-90a3-c72468b85dce/scratch"
)

W_NUT, W_12 = 0.0670, 0.0830


def u_of(f: float) -> float:
    return 1.0 - 2.0 ** (-f / 12.0)


def width_at(u: float) -> float:
    return W_NUT + (W_12 - W_NUT) * (u / 0.5)


def pl(u: float, v: float) -> tuple[float, float]:
    return (u, (v - 0.5) * width_at(u))


CORNERS_UV = np.float32([pl(0.0, 0.0), pl(0.0, 1.0), pl(0.5, 0.0), pl(0.5, 1.0)])


def H_from_label(lab: dict) -> np.ndarray:
    uA, uB = u_of(lab["A"]), u_of(lab["B"])
    src = np.float32([pl(uA, 0.0), pl(uA, 1.0), pl(uB, 0.0), pl(uB, 1.0)])
    return cv2.getPerspectiveTransform(src, np.float32(lab["p"])).astype(np.float64)


def H_from_corners(P4: np.ndarray) -> np.ndarray:
    return cv2.getPerspectiveTransform(CORNERS_UV, np.float32(P4)).astype(np.float64)


def proj(H: np.ndarray, pts) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    p = np.c_[pts, np.ones(len(pts))] @ H.T
    return p[:, :2] / p[:, 2:3]


def board_poly(H: np.ndarray, f_hi: float = 16.0, margin: float = 0.10) -> np.ndarray:
    us = np.linspace(u_of(0.0), u_of(f_hi), 12)
    top = [pl(float(u), -margin) for u in us]
    bot = [pl(float(u), 1.0 + margin) for u in us[::-1]]
    return np.int32(np.round(proj(H, top + bot)))


def hand_and_ts_mask(fr: np.ndarray, H: np.ndarray) -> np.ndarray:
    """1 = valid rigid guitar pixel, 0 = skin/highlight inside fretboard hand zone, timestamp, or border."""
    h, w = fr.shape[:2]
    ycc = cv2.cvtColor(fr, cv2.COLOR_BGR2YCrCb)
    Y = ycc[:, :, 0].astype(np.int16)
    cr = ycc[:, :, 1].astype(np.int16)
    cb = ycc[:, :, 2].astype(np.int16)
    fb_zone = np.zeros((h, w), np.uint8)
    fb_poly = np.int32(np.round(proj(H, [pl(0.01, -0.7), pl(0.54, -0.7), pl(0.54, 2.2), pl(0.01, 2.2)])))
    cv2.fillPoly(fb_zone, [fb_poly], 1)
    skin_seed = ((cr >= 137) & (cr <= 188) & (cb >= 78) & (cb <= 129) & (fb_zone > 0)).astype(np.uint8)
    skin_seed = cv2.morphologyEx(skin_seed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    near_skin = cv2.dilate(skin_seed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    hand_mask = (skin_seed | ((Y > 205) & (near_skin > 0) & (fb_zone > 0))).astype(np.uint8)
    hand_dil = cv2.dilate(hand_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    valid = np.ones((h, w), np.uint8)
    valid[hand_dil > 0] = 0
    valid[int(h * 0.71):, int(w * 0.45):] = 0
    valid[:4, :] = 0
    valid[-4:, :] = 0
    valid[:, :4] = 0
    valid[:, -4:] = 0
    return valid


def guitar_roi_mask(fr: np.ndarray, H: np.ndarray) -> np.ndarray:
    h, w = fr.shape[:2]
    m = np.zeros((h, w), np.uint8)
    hs = [pl(-0.28, -0.65), pl(0.0, -0.35), pl(0.0, 1.35), pl(-0.28, 1.65)]
    fb = [pl(-0.02, -0.22), pl(0.58, -0.22), pl(0.58, 1.22), pl(-0.02, 1.22)]
    ub = [pl(0.48, -1.8), pl(0.72, -1.8), pl(0.72, 0.30), pl(0.48, 0.30)]
    for poly_uv in (hs, fb, ub):
        cv2.fillPoly(m, [np.int32(np.round(proj(H, poly_uv)))], 1)
    return m & hand_and_ts_mask(fr, H)


def step_affine_reg(g0: np.ndarray, g1: np.ndarray, fr0: np.ndarray, P0: np.ndarray) -> tuple[np.ndarray, int]:
    H0 = H_from_corners(P0)
    m = guitar_roi_mask(fr0, H0)
    p0 = cv2.goodFeaturesToTrack(g0, maxCorners=600, qualityLevel=0.003, minDistance=4, mask=m * 255, blockSize=5)
    if p0 is None or len(p0) < 8:
        return P0.copy(), 0
    lk = dict(winSize=(21, 21), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 0.008))
    p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, **lk)
    pb, stb, _ = cv2.calcOpticalFlowPyrLK(g1, g0, p1, None, **lk)
    fb = np.linalg.norm((pb - p0).reshape(-1, 2), axis=1)
    ok = (st.ravel() == 1) & (stb.ravel() == 1) & (fb < 0.5)
    if ok.sum() < 8:
        return P0.copy(), int(ok.sum())
    M_sim, inl = cv2.estimateAffinePartial2D(
        p0[ok], p1[ok], method=cv2.RANSAC, ransacReprojThreshold=0.85, maxIters=4000, confidence=0.9995
    )
    if M_sim is None:
        return P0.copy(), 0
    L12 = float(np.linalg.norm(0.5 * (P0[0] + P0[1]) - 0.5 * (P0[2] + P0[3])))
    if L12 >= 260.0 and ok.sum() >= 30:
        M_aff, inl_a = cv2.estimateAffine2D(
            p0[ok], p1[ok], method=cv2.RANSAC, ransacReprojThreshold=0.90, maxIters=4000, confidence=0.9995
        )
        if M_aff is not None and inl_a.sum() >= 25:
            s_sim = float(np.hypot(M_sim[0, 0], M_sim[1, 0]))
            sv = np.linalg.svd(M_aff[:, :2], compute_uv=False)
            if 0.95 * s_sim <= sv[0] <= 1.05 * s_sim and 0.95 * s_sim <= sv[1] <= 1.05 * s_sim:
                alpha = float(np.clip((L12 - 260.0) / 80.0, 0.0, 0.85))
                M = (1.0 - alpha) * M_sim + alpha * M_aff
                return (P0 @ M[:, :2].T) + M[:, 2], int(inl_a.sum())
    P1 = (P0 @ M_sim[:, :2].T) + M_sim[:, 2]
    return P1, int(inl.sum())


def fret_dis_mean(Pa: np.ndarray, Pb: np.ndarray) -> float:
    """Measure fwd/bwd disagreement across all 3 rails (v=0.0, 0.5, 1.0) in fret-width units."""
    Ha, Hb = H_from_corners(Pa), H_from_corners(Pb)
    errs = []
    for f in range(0, 13):
        f_next = (f + 1) if f < 12 else 11
        gap = np.linalg.norm(proj(Hb, [pl(u_of(f_next), 0.5)])[0] - proj(Hb, [pl(u_of(f), 0.5)])[0])
        for v in (0.0, 0.5, 1.0):
            pa = proj(Ha, [pl(u_of(f), v)])[0]
            pb = proj(Hb, [pl(u_of(f), v)])[0]
            errs.append(float(np.linalg.norm(pa - pb) / max(gap, 1e-6)))
    return float(np.mean(errs))


def extract_vision_tracks_10fps(frames: list[np.ndarray], fps: float, board_tracks: list[dict]) -> list[dict]:
    """Remap onto true tapered (u,v) canonical grid and extract upper-65% hand span + thumb at 10 fps."""
    N = len(frames)
    sample_fps = 10.0
    n_samples = int(round(30.0 * sample_fps))

    CW, CH_EXT = 420, 108
    U_MIN, U_MAX = 0.0, 0.58
    V_MIN, V_MAX = -0.30, 1.05
    us = np.linspace(U_MIN, U_MAX, CW, dtype=np.float64)
    vs = np.linspace(V_MIN, V_MAX, CH_EXT, dtype=np.float64)
    UG, VG = np.meshgrid(us, vs)
    YB = (VG - 0.5) * (W_NUT + (W_12 - W_NUT) * (UG / 0.5))
    PTS_BOARD = np.stack([UG.ravel(), YB.ravel()], axis=1)

    y_v0 = int(round((0.0 - V_MIN) / (V_MAX - V_MIN) * (CH_EXT - 1)))      # E6 top rail (~24)
    y_u65 = int(round((0.65 - V_MIN) / (V_MAX - V_MIN) * (CH_EXT - 1)))    # upper 65% cutoff (~75)
    y_t0 = max(0, int(round((-0.22 - V_MIN) / (V_MAX - V_MIN) * (CH_EXT - 1))))
    y_t1 = min(CH_EXT, int(round((0.14 - V_MIN) / (V_MAX - V_MIN) * (CH_EXT - 1))))

    def x_to_fret(x_px: float) -> float:
        u = U_MIN + (x_px / float(CW - 1)) * (U_MAX - U_MIN)
        return float(-12.0 * math.log2(max(0.18, 1.0 - u)))

    x_lo = int(round((0.025 - U_MIN) / (U_MAX - U_MIN) * (CW - 1)))
    x_hi = int(round((0.505 - U_MIN) / (U_MAX - U_MIN) * (CW - 1)))

    warps = []
    sample_bt = []
    for k in range(n_samples):
        fidx = min(N - 1, int(round((k / sample_fps) * fps)))
        bt = board_tracks[fidx]
        H = np.array(bt["H"], dtype=np.float64)
        img_pts = proj(H, PTS_BOARD).reshape(CH_EXT, CW, 2).astype(np.float32)
        w = cv2.remap(frames[fidx], img_pts[:, :, 0], img_pts[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        warps.append(w)
        sample_bt.append(bt)

    closeup_idx = [k for k, bt in enumerate(sample_bt) if bt["L12_px"] >= 140.0 and bt["conf"] >= 0.55]
    if len(closeup_idx) < 20:
        closeup_idx = list(range(n_samples))
    stack = np.stack([warps[k] for k in closeup_idx], axis=0)
    bg = np.percentile(stack, 18, axis=0).astype(np.uint8)
    g_bg = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY).astype(np.float32)

    out = []
    prev_sub = None
    for k in range(n_samples):
        t_s = round(k / sample_fps, 2)
        site_t = round(57.0 + t_s, 2)
        bt = sample_bt[k]
        w = warps[k]
        gw = cv2.cvtColor(w, cv2.COLOR_BGR2GRAY).astype(np.float32)
        ycrcb = cv2.cvtColor(w, cv2.COLOR_BGR2YCrCb).astype(np.float32)
        cr, cb = ycrcb[:, :, 1], ycrcb[:, :, 2]
        skin_p = np.clip((cr - 132.0) / 22.0, 0.0, 1.0) * np.clip((142.0 - cb) / 24.0, 0.0, 1.0)
        fg = (
            0.60 * np.maximum(0.0, gw - g_bg) + 0.40 * np.linalg.norm(w.astype(np.float32) - bg.astype(np.float32), axis=2)
        ) * (0.55 + 0.45 * skin_p)
        fg = cv2.GaussianBlur(fg, (5, 5), 0)

        fb_fg = fg[y_v0:y_u65, :]
        sub = fb_fg[:, x_lo:x_hi]
        noise = float(np.percentile(sub, 35))
        peak = float(np.percentile(sub, 98))

        cur_b = cv2.GaussianBlur(sub, (11, 11), 0)
        flux = float(np.mean(np.abs(cur_b - prev_sub))) if prev_sub is not None else 0.0
        prev_sub = cur_b

        base_rec = {
            "t": t_s,
            "site_t": site_t,
            "corners": bt["corners"],
            "L12_px": bt["L12_px"],
            "L_px": round(2.0 * bt["L12_px"], 1),
            "conf": bt["conf"],
            "disagree_frets": bt["disagree_frets"],
            "flux": round(flux, 2),
        }

        if bt["conf"] < 0.55 or bt["L12_px"] < 115.0 or (peak - noise < 14.0):
            base_rec["vis"] = False
            out.append(base_rec)
            continue

        thr = noise + 0.36 * (peak - noise)
        mask = (fb_fg > thr).astype(np.uint8)
        mask[:, :x_lo] = 0
        mask[:, x_hi:] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

        col_mass = mask.sum(axis=0).astype(np.float32)
        win = max(25, int(CW * 0.16))
        conv = np.convolve(col_mass, np.ones(win, dtype=np.float32), mode="same")
        hc = int(np.argmax(conv))
        span_px = int(CW * 0.18)
        xa_h, xb_h = max(x_lo, hc - span_px), min(x_hi, hc + span_px)
        active_cols = np.where(col_mass[xa_h:xb_h] >= (y_u65 - y_v0) * 0.22)[0] + xa_h
        if len(active_cols) < 5:
            base_rec["vis"] = False
            out.append(base_rec)
            continue

        x_f_lo = float(np.percentile(active_cols, 12))
        x_f_hi = float(np.percentile(active_cols, 88))
        x_f_mid = float(np.median(active_cols))
        f_lo = round(x_to_fret(x_f_lo), 2)
        f_hi = round(x_to_fret(x_f_hi), 2)
        f_mid = round(x_to_fret(x_f_mid), 2)

        t_xa = max(x_lo, int(x_f_lo) - 20)
        t_xb = min(x_hi, int(x_f_mid) + 6)
        thumb_band = fg[y_t0:y_t1, t_xa:t_xb]
        thumb_col = thumb_band.mean(axis=0)
        thumb_over, f_thumb = False, None
        if len(thumb_col) >= 5:
            t_on = np.where(thumb_col > noise + 0.36 * (peak - noise))[0] + t_xa
            if len(t_on) >= 5:
                splits = np.where(np.diff(t_on) > 4)[0] + 1
                segs = [s for s in np.split(t_on, splits) if len(s) >= 5]
                if segs:
                    tf = x_to_fret(float(np.mean(segs[0])))
                    if tf <= f_lo + 0.8 and tf <= f_mid + 0.2:
                        thumb_over = True
                        f_thumb = round(tf, 2)

        base_rec.update({
            "vis": True,
            "f_lo": f_lo,
            "f_mid": f_mid,
            "f_hi": f_hi,
            "thumb_over": thumb_over,
            "f_thumb": f_thumb,
        })
        out.append(base_rec)

    return out


def main():
    cv2.setRNGSeed(42)
    t0 = time.time()

    labels = json.loads((LAB / "fret_labels.json").read_text())
    cap = cv2.VideoCapture(str(LAB / "clip.mp4"))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    N = len(frames)
    H_img, W_img = frames[0].shape[:2]
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]

    keys = sorted(
        (int(round(float(t) * fps)), float(t), proj(H_from_label(lab), CORNERS_UV))
        for t, lab in labels.items()
        if isinstance(lab, dict) and lab.get("ok", True)
    )
    key_set = {k for k, _, _ in keys}
    print(f"[track] {N} frames @ {fps:.0f} fps ({W_img}x{H_img}), keyframes={[k for k, _, _ in keys]}")

    P_all = [None] * N
    dis_mean = np.zeros(N, dtype=np.float64)

    # Interior intervals with Brownian-bridge endpoint closure
    for seg_i in range(len(keys) - 1):
        ka, ta, Pa = keys[seg_i]
        kb, tb, Pb = keys[seg_i + 1]
        L = kb - ka
        Pf = [None] * (L + 1)
        Pf[0] = Pa.copy()
        for s in range(L):
            Pf[s + 1], _ = step_affine_reg(grays[ka + s], grays[ka + s + 1], frames[ka + s], Pf[s])

        Pb_arr = [None] * (L + 1)
        Pb_arr[L] = Pb.copy()
        for s in range(L, 0, -1):
            Pb_arr[s - 1], _ = step_affine_reg(grays[ka + s], grays[ka + s - 1], frames[ka + s], Pb_arr[s])

        Df = Pf[L] - Pb
        Db = Pb_arr[0] - Pa
        for s in range(L + 1):
            if s == 0:
                P_all[ka] = Pa.copy()
                dis_mean[ka] = 0.0
            elif s == L:
                P_all[kb] = Pb.copy()
                dis_mean[kb] = 0.0
            else:
                w = s / float(L)
                Pf_c = Pf[s] - w * Df
                Pb_c = Pb_arr[s] - (1.0 - w) * Db
                P_all[ka + s] = (1.0 - w) * Pf_c + w * Pb_c
                dis_mean[ka + s] = fret_dis_mean(Pf_c, Pb_c)

    # Leading tail 0 .. k0 - 1 (backward from k0)
    k0, _, P0 = keys[0]
    P = P0.copy()
    for i in range(k0, 0, -1):
        P, _ = step_affine_reg(grays[i], grays[i - 1], frames[i], P)
        P_all[i - 1] = P.copy()
        dis_mean[i - 1] = 0.03 + 0.003 * (k0 - (i - 1))

    # Trailing tail k_last + 1 .. N - 1 (forward from k_last)
    k_last, _, P_last = keys[-1]
    P = P_last.copy()
    for i in range(k_last, N - 1):
        P, _ = step_affine_reg(grays[i], grays[i + 1], frames[i], P)
        P_all[i + 1] = P.copy()
        dis_mean[i + 1] = 0.03 + 0.004 * ((i + 1) - k_last)

    # Gentle 3-frame temporal polish strictly on non-keyframe frames
    P_sm = [p.copy() for p in P_all]
    for i in range(1, N - 1):
        if i not in key_set:
            P_sm[i] = 0.2 * P_all[i - 1] + 0.6 * P_all[i] + 0.2 * P_all[i + 1]
    P_all = P_sm

    board_tracks = []
    for i in range(N):
        P4 = P_all[i]
        H_i = H_from_corners(P4)
        L12_px = float(np.linalg.norm(0.5 * (P4[0] + P4[1]) - 0.5 * (P4[2] + P4[3])))
        dis = float(dis_mean[i])
        conf = float(np.clip(1.0 - dis / 0.35, 0.0, 1.0) * np.clip((L12_px - 85.0) / 40.0, 0.0, 1.0))
        board_tracks.append({
            "i": i,
            "t": round(i / fps, 3),
            "site_t": round(57.0 + i / fps, 3),
            "corners": [[round(float(x), 2), round(float(y), 2)] for x, y in P4],
            "H": H_i.tolist(),
            "L12_px": round(L12_px, 2),
            "disagree_frets": round(dis, 3),
            "conf": round(conf, 3),
            "key": i in key_set,
        })

    (LAB / "board_tracks.json").write_text(
        json.dumps({"fps": fps, "w": W_img, "h": H_img, "W_NUT": W_NUT, "W_12": W_12, "tracks": board_tracks})
    )

    k_end = keys[-1][0]
    int_dis = dis_mean[k0 : k_end + 1]
    print(
        f"[track] Interior [{k0}..{k_end}] fwd/bwd diff: median={np.median(int_dis):.3f}f, "
        f"p95={np.percentile(int_dis, 95):.3f}f, max={int_dis.max():.3f}f"
    )
    all_conf = np.array([b["conf"] for b in board_tracks])
    print(f"[track] Confidence >=0.55 on {(all_conf >= 0.55).sum()}/{N} frames")

    vis_tracks = extract_vision_tracks_10fps(frames, fps, board_tracks)
    (LAB / "vision_tracks.json").write_text(json.dumps(vis_tracks, indent=2))
    n_vis = sum(1 for v in vis_tracks if v["vis"])
    n_th = sum(1 for v in vis_tracks if v.get("thumb_over"))
    print(f"[track] 10fps vision_tracks: hand visible {n_vis}/{len(vis_tracks)}, thumb-over {n_th}/{n_vis}")

    # 16-panel non-keyframe proof sheet (full 4x4 grid across every interval midpoint & transition)
    audit_ts = [0.3, 2.5, 4.2, 5.6, 8.8, 10.5, 11.8, 14.8, 16.5, 17.6, 19.2, 21.2, 23.5, 25.5, 26.6, 29.0]
    tiles = []
    for at in audit_ts:
        i = min(N - 1, int(round(at * fps)))
        bt = board_tracks[i]
        fr = frames[i].copy()
        H = np.array(bt["H"], dtype=np.float64)
        big = cv2.resize(fr, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

        # Subtle teal rails (v=0, v=1) - NO interior string grid
        for v_rail in (0.0, 1.0):
            ra, rb = proj(H, [pl(u_of(0.0), v_rail), pl(u_of(16.0), v_rail)]) * 2
            cv2.line(big, tuple(np.int32(np.round(ra))), tuple(np.int32(np.round(rb))), (190, 210, 80), 1, cv2.LINE_AA)

        # Thin full-width fret lines 0..16 + labels 0, 3, 5, 7, 9, 12, 14
        for f in range(0, 17):
            fa, fb = proj(H, [pl(u_of(f), -0.02), pl(u_of(f), 1.02)]) * 2
            col = (60, 60, 255) if f == 0 else ((0, 235, 255) if f in (3, 5, 7, 9, 12, 14) else (245, 245, 245))
            cv2.line(big, tuple(np.int32(np.round(fa))), tuple(np.int32(np.round(fb))), col, 2 if f in (0, 12) else 1, cv2.LINE_AA)
            if f in (0, 3, 5, 7, 9, 12, 14):
                c = proj(H, [pl(u_of(f) - 0.005, -0.52)])[0] * 2
                cv2.putText(big, str(f), (int(c[0]) - 5, int(c[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)

        poly = board_poly(H, 15.0, 0.95) * 2
        x0, y0 = np.maximum(poly.min(0) - 24, 0)
        x1, y1 = np.minimum(poly.max(0) + 24, [big.shape[1], big.shape[0]])
        crop = big[y0:y1, x0:x1]
        tile = np.full((280, 480, 3), 20, np.uint8)
        if crop.size > 0:
            s = min(480.0 / crop.shape[1], 246.0 / crop.shape[0])
            cr = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            ox = (480 - cr.shape[1]) // 2
            tile[32 : 32 + cr.shape[0], ox : ox + cr.shape[1]] = cr

        m_s, sec_s = divmod(57.0 + at, 60.0)
        low_res = bt["L12_px"] < 115.0 or bt["conf"] < 0.35
        status_tag = "LOW-RES WIDE" if low_res else f"conf {bt['conf']:.2f}"
        hdr_txt = f"{int(m_s):02d}:{sec_s:04.1f} (t={at:4.1f}s) | L12={bt['L12_px']:.0f}px | {status_tag} | diff={bt['disagree_frets']:.2f}f"
        hdr_col = (120, 195, 255) if low_res else (120, 255, 165)
        cv2.putText(tile, hdr_txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, hdr_col, 1, cv2.LINE_AA)
        tiles.append(tile)

    rows = [np.hstack(tiles[r : r + 4]) for r in range(0, 16, 4)]
    audit_img = np.vstack(rows)
    for out_name in ("lab_30s_frets_audit_v4.jpg", "lab_30s_frets_audit.jpg"):
        out_p = SCRATCH / out_name
        cv2.imwrite(str(out_p), audit_img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    print(f"[track] Done in {time.time() - t0:.1f}s -> {SCRATCH / 'lab_30s_frets_audit.jpg'}")


if __name__ == "__main__":
    main()
