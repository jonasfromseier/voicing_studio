#!/usr/bin/env python3
"""
30-second Lab Vision Tracker for Margaret Set 1 (00:57.0 .. 01:27.0):
  - Runs on native 626x480 clip.mp4 at 10 fps (300 frames)
  - Uses fret-wire comb + white pearl inlay dots (3,5,7,9 + double-dot 12) +
    bone nut (0) + spruce body joint (14) across FULL zoom range (L_px = 220..1050)
  - Globally locks (nut_x, L_px) smoothly across zooms via Viterbi temporal DP
  - Measures reliable hand features: exact fret span [f_lo..f_hi], thumb-over-E6
    (checking above + on top rail), and canonical hand-shape flux (grip changes!)
  - Outputs /home/antigravity/lab_m1_30s/vision_tracks.json and
    scratch/lab_30s_frets_audit.jpg (minimal top-edge ticks only!)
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


def detect_neck_strip(frame: np.ndarray):
    """Find neck angle, top/bottom rails (yt, yb), and fret-wire slant on native 626x480 frame."""
    H, W = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # Search right 78% of frame where neck lives (avoids left jacket/body edges)
    x_roi0 = int(W * 0.18)
    y_roi0, y_roi1 = int(H * 0.25), int(H * 0.90)
    roi = gray[y_roi0:y_roi1, x_roi0:]

    gy = np.abs(cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=3))
    gy_u8 = np.clip(gy / (np.percentile(gy, 98) + 1e-6) * 255, 0, 255).astype(np.uint8)
    edges = cv2.Canny(gy_u8, 45, 130)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=25, minLineLength=int(W * 0.12), maxLineGap=24)

    best_ang = -25.0
    best_yc = H * 0.56
    if lines is not None:
        cands = []
        for lx1, ly1, lx2, ly2 in lines.reshape(-1, 4):
            dx, dy = float(lx2 - lx1), float(ly2 - ly1)
            if abs(dx) < 15:
                continue
            if dx < 0:
                dx, dy = -dx, -dy
            ang = math.degrees(math.atan2(dy, dx))
            if -34.0 <= ang <= -15.0:
                # Project line to x = W * 0.65 so yc is comparable across lines
                mx = x_roi0 + 0.5 * (lx1 + lx2)
                my = y_roi0 + 0.5 * (ly1 + ly2)
                y_ref = my + math.tan(math.radians(ang)) * (W * 0.65 - mx)
                cands.append((math.hypot(dx, dy), ang, y_ref))
        if cands:
            cands.sort(key=lambda c: -c[0])
            top = cands[:18]
            ws = np.array([c[0] for c in top], dtype=np.float32)
            angs = np.array([c[1] for c in top], dtype=np.float32)
            ord_a = np.argsort(angs)
            cdf = np.cumsum(ws[ord_a]) / np.sum(ws)
            best_ang = float(angs[ord_a[np.searchsorted(cdf, 0.5)]])
            inliers = [c for c in top if abs(c[1] - best_ang) <= 4.0]
            if inliers:
                best_yc = float(np.median([c[2] for c in inliers]))

    # Rotate around (W*0.65, best_yc) so neck becomes strictly horizontal
    cx, cy = W * 0.65, best_yc
    M = cv2.getRotationMatrix2D((cx, cy), best_ang, 1.0)
    M_inv = cv2.invertAffineTransform(M)
    rot = cv2.warpAffine(gray, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # Locate top (E6) and bottom (e1) rails of the dark rosewood fretboard
    band_h = max(24, int(H * 0.24))
    ya, yb = max(4, int(cy - band_h)), min(H - 4, int(cy + band_h))
    sub = rot[ya:yb, int(W * 0.20):]
    gx_sub = np.abs(cv2.Sobel(sub, cv2.CV_32F, 1, 0, ksize=3))
    gy_sub = np.abs(cv2.Sobel(sub, cv2.CV_32F, 0, 1, ksize=3))

    row_gx = np.percentile(gx_sub, 75, axis=1)
    row_gy = np.percentile(gy_sub, 72, axis=1)
    row_luma = np.percentile(sub, 40, axis=1)
    row_gx /= np.max(row_gx) + 1e-6
    row_gy /= np.max(row_gy) + 1e-6
    row_dark = 1.0 - (row_luma - row_luma.min()) / (row_luma.max() - row_luma.min() + 1e-6)

    # Neck height spans 18 px (wide shot) up to 96 px (extreme macro at t=21s!)
    min_h, max_h = 18, min(104, sub.shape[0] - 6)
    best_sc = -1e9
    best_yt, best_yb = int(cy - 14), int(cy + 14)
    S = len(row_gx)
    for y_t in range(2, S - min_h - 2):
        for h_b in range(min_h, min(max_h + 1, S - y_t - 2), 2):
            y_b = y_t + h_b
            edge_sc = 0.5 * (row_gy[y_t] + row_gy[y_b])
            inner_gx = float(row_gx[y_t + 2 : y_b - 1].mean())
            inner_dark = float(row_dark[y_t + 2 : y_b - 1].mean())
            # Prefer dark interior with bright borders (white binding + fret wires!)
            sc = 0.50 * edge_sc + 0.30 * inner_gx + 0.35 * inner_dark
            if sc > best_sc:
                best_sc = sc
                best_yt = ya + y_t
                best_yb = ya + y_b

    neck_h = max(16.0, float(best_yb - best_yt))
    strip = rot[max(0, best_yt + 1) : min(H, best_yb), :]
    sh, sw = strip.shape[:2]

    # Sweep fret-wire slant angle (-26 .. -6 deg) to shear fret wires strictly vertical
    best_slant = -16.0
    best_sharp = -1e9
    best_sheared = strip
    best_fret_sig = None
    for sdeg in np.linspace(-26.0, -4.0, 15):
        k_sh = math.tan(math.radians(sdeg))
        M_sh = np.array([[1.0, k_sh, -k_sh * (sh - 1) * 0.5], [0.0, 1.0, 0.0]], dtype=np.float32)
        warped = cv2.warpAffine(strip, M_sh, (sw, sh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        th = cv2.morphologyEx(warped, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 1)))
        sig = np.percentile(th, 75, axis=0)
        sharp = float(np.percentile(sig, 96) - np.percentile(sig, 45))
        if sharp > best_sharp:
            best_sharp = sharp
            best_slant = float(sdeg)
            best_sheared = warped
            best_fret_sig = sig

    return {
        "ang": best_ang,
        "yt": best_yt,
        "yb": best_yb,
        "neck_h": neck_h,
        "slant": best_slant,
        "M": M,
        "M_inv": M_inv,
        "rot": rot,
        "sheared": best_sheared,
        "fret_sig": best_fret_sig,
    }


def score_fret_grid(det: dict, L_grid: np.ndarray, xn_grid: np.ndarray):
    """
    Compute 2D score matrix (len(L_grid), len(xn_grid)) combining:
      1. Logarithmic fret wires at f=1..14
      2. Single pearl inlay dots at fret centers 3, 5, 7, 9 (and negative at 1,2,4,6,8,10,11)
      3. Double pearl inlay dots uniquely at fret 12 center!
      4. Bright bone nut at f=0 + no fret wire at f=-1
      5. Physical neck-height-to-scale-length prior (standard acoustic guitar L / neck_h ≈ 12.2!)
    """
    rot = det["rot"]
    H, W = rot.shape[:2]
    sheared = det["sheared"]
    sh, sw = sheared.shape[:2]
    yt, yb, neck_h = det["yt"], det["yb"], det["neck_h"]

    # 1. Fret-wire signal (bright thin vertical lines)
    fsig = np.clip(det["fret_sig"] / (np.percentile(det["fret_sig"], 97) + 1e-6), 0, 1.5)
    fret_sm = cv2.GaussianBlur(fsig.reshape(1, -1), (0, 0), 1.4)[0]

    # 2. Small bright dot inlay signals (2D morphological top-hat removes broad hand skin!)
    dot_k = max(5, int(round(neck_h * 0.28)) | 1)
    dot_th = cv2.morphologyEx(sheared, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dot_k, dot_k)))
    dot_norm = np.clip(dot_th / (np.percentile(dot_th, 99.0) + 1e-6), 0, 1.5)

    r_top_a, r_top_b = max(0, int(sh * 0.14)), max(2, int(sh * 0.40))
    r_mid_a, r_mid_b = max(1, int(sh * 0.36)), max(3, int(sh * 0.64))
    r_bot_a, r_bot_b = max(2, int(sh * 0.60)), min(sh, max(4, int(sh * 0.86)))

    mid_dot = dot_norm[r_mid_a:r_mid_b, :].max(axis=0)
    top_dot = dot_norm[r_top_a:r_top_b, :].max(axis=0)
    bot_dot = dot_norm[r_bot_a:r_bot_b, :].max(axis=0)
    dbl_dot = np.minimum(top_dot, bot_dot)

    mid_dot = cv2.GaussianBlur(mid_dot.reshape(1, -1), (0, 0), 1.8)[0]
    dbl_dot = cv2.GaussianBlur(dbl_dot.reshape(1, -1), (0, 0), 1.8)[0]

    # 3. Bone nut signal (bright vertical ridge spanning fretboard)
    nut_med = np.percentile(sheared, 55, axis=0)
    nut_ridge = cv2.morphologyEx(nut_med[None, :], cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (13, 1)))[0]
    nut_ridge = np.clip(nut_ridge / (np.percentile(nut_ridge, 98) + 1e-6), 0, 1.5)

    # 4. Spruce body edge below neck (helps anchor fret ~14)
    by0, by1 = min(H - 2, yb + 4), min(H, yb + max(12, int(neck_h * 0.7)))
    below_luma = rot[by0:by1, :].mean(axis=0) if by1 > by0 else np.zeros(W, dtype=np.float32)
    below_norm = np.clip(
        (below_luma - np.percentile(below_luma, 30)) / (np.percentile(below_luma, 92) - np.percentile(below_luma, 30) + 1e-6),
        0, 1,
    )
    nut_clean = nut_ridge * (1.0 - 0.65 * below_norm)

    # Evaluate vectorized grid
    r_f = np.array([1.0 - (2.0 ** (-f / 12.0)) for f in range(15)], dtype=np.float32)
    r_mid = 0.5 * (r_f[:-1] + r_f[1:])  # fret centers for frets 1..14 (index f-1 => fret f)

    # Fret wire positions: (nL, nX, 15)
    xs = xn_grid[None, :, None] - np.round(L_grid[:, None] * r_f[None, :]).astype(np.int32)[:, None, :]
    vf = (xs[:, :, 1:] >= 4) & (xs[:, :, 1:] < W - 4)
    xc = np.clip(xs[:, :, 1:], 0, W - 1)
    cnt_f = vf.sum(axis=2)
    fret_sc = np.where(cnt_f >= 4, np.where(vf, fret_sm[xc], 0.0).sum(axis=2) / np.maximum(1, cnt_f), -6.0)

    # Fret center positions for inlays: (nL, nX, 14) -> index k = fret (k+1)
    xmc = xn_grid[None, :, None] - np.round(L_grid[:, None] * r_mid[None, :]).astype(np.int32)[:, None, :]
    vm = (xmc >= 4) & (xmc < W - 4)
    xmc_clip = np.clip(xmc, 0, W - 1)

    single_idxs = [2, 4, 6, 8]       # frets 3, 5, 7, 9
    empty_idxs = [0, 1, 3, 5, 7, 9, 10]  # frets 1, 2, 4, 6, 8, 10, 11
    dbl_idx = 11                     # fret 12

    s_vis = vm[:, :, single_idxs]
    s_mean = np.where(s_vis.sum(axis=2) > 0, np.where(s_vis, mid_dot[xmc_clip[:, :, single_idxs]], 0.0).sum(axis=2) / np.maximum(1, s_vis.sum(axis=2)), 0.0)

    e_vis = vm[:, :, empty_idxs]
    e_mean = np.where(e_vis.sum(axis=2) > 0, np.where(e_vis, mid_dot[xmc_clip[:, :, empty_idxs]], 0.0).sum(axis=2) / np.maximum(1, e_vis.sum(axis=2)), 0.0)

    d_vis = vm[:, :, dbl_idx]
    d_val = np.where(d_vis, dbl_dot[xmc_clip[:, :, dbl_idx]], 0.0)
    # Penalize double-dot appearing at any non-12 fret (frets 8,9,10,11,13,14) so fret 12 locks uniquely!
    non12_idxs = [7, 8, 9, 10, 12, 13]
    n12_vis = vm[:, :, non12_idxs]
    n12_max = np.where(n12_vis, dbl_dot[xmc_clip[:, :, non12_idxs]], 0.0).max(axis=2)
    inlay_sc = 0.90 * (s_mean - 0.72 * e_mean) + 1.55 * d_val - 1.15 * n12_max

    # Nut bonus when visible + neutral baseline when nut zooms off-screen (x >= W-4) so off-screen nut is NEVER pulled onto fret 2!
    xn_in = (xn_grid >= 4) & (xn_grid < W - 4)
    xn_off_right = xn_grid >= (W - 4)
    xn_clip = np.clip(xn_grid, 0, W - 1)
    nut_b = np.where(xn_in, 0.65 * nut_clean[xn_clip], np.where(xn_off_right, 0.35, 0.0))[None, :]

    d1 = np.round(L_grid * float(r_f[1])).astype(np.int32)
    x_neg1 = xn_grid[None, :] + d1[:, None]
    neg1_in = (x_neg1 >= 4) & (x_neg1 < W - 4)
    neg1_pen = np.where(neg1_in, 1.05 * fret_sm[np.clip(x_neg1, 0, W - 1)], 0.0)
    # Also check f=-2 (if visible fretboard continues right of claimed nut!)
    x_neg2 = xn_grid[None, :] + np.round(L_grid * float(r_f[2])).astype(np.int32)[:, None]
    neg2_in = (x_neg2 >= 4) & (x_neg2 < W - 4)
    neg1_pen = neg1_pen + np.where(neg2_in, 0.65 * fret_sm[np.clip(x_neg2, 0, W - 1)], 0.0)

    # Acoustic guitar aspect ratio prior: scale length / neck width ≈ 12.2 (allow generous width 9..16)
    expected_L = neck_h * 12.2
    ratio_err = np.abs(np.log(L_grid / max(120.0, expected_L)))
    aspect_pen = 0.85 * np.maximum(0.0, ratio_err - 0.18) ** 2 * 6.0

    # Body-joint bonus: fret 14 sits near bright spruce body below neck, fret 10 sits over dark background
    x_f14 = xmc[:, :, 13]
    x_f10 = xmc[:, :, 9]
    body_b = np.where((x_f14 >= 4) & (x_f14 < W - 4), 0.25 * below_norm[np.clip(x_f14, 0, W - 1)], 0.0)
    body_b -= np.where((x_f10 >= 4) & (x_f10 < W - 4), 0.15 * below_norm[np.clip(x_f10, 0, W - 1)], 0.0)

    total = fret_sc + inlay_sc + nut_b - neg1_pen + body_b - aspect_pen[:, None]
    return total.astype(np.float32)


def make_quad(det: dict, L_px: float, xn: float) -> np.ndarray:
    k_sh = math.tan(math.radians(det["slant"]))
    half_h = 0.5 * det["neck_h"]
    M_inv = det["M_inv"]
    yt, yb = float(det["yt"]), float(det["yb"])

    def r2i(xr, yr):
        p = M_inv @ np.array([xr, yr, 1.0], dtype=np.float64)
        return [float(p[0]), float(p[1])]

    x_f12 = xn - 0.5 * L_px
    return np.array([
        r2i(xn + k_sh * half_h, yt),
        r2i(xn - k_sh * half_h, yb),
        r2i(x_f12 + k_sh * half_h, yt),
        r2i(x_f12 - k_sh * half_h, yb),
    ], dtype=np.float32)


def quad_to_H(quad: np.ndarray):
    src = np.array([[0.0, 0.0], [0.0, 1.0], [0.5, 0.0], [0.5, 1.0]], dtype=np.float32)
    return cv2.getPerspectiveTransform(src, quad.astype(np.float32)), cv2.getPerspectiveTransform(quad.astype(np.float32), src)


def main():
    t0 = time.time()
    clip_mp4 = LAB / "clip.mp4"
    cap = cv2.VideoCapture(str(clip_mp4))
    vid_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    sample_fps = 10.0
    dur_s = 30.0
    n_samples = int(round(dur_s * sample_fps))
    target_map = {int(round((k / sample_fps) * vid_fps)): k for k in range(n_samples)}
    max_fidx = max(target_map.keys())

    frames = [None] * n_samples
    times = [k / sample_fps for k in range(n_samples)]
    fidx = 0
    while fidx <= max_fidx:
        ok, fr = cap.read()
        if not ok:
            break
        if fidx in target_map:
            frames[target_map[fidx]] = fr
        fidx += 1
    cap.release()

    # Pass 1: Neck strip detection + smooth neck_h / angle / slant across frames
    dets = []
    for k, fr in enumerate(frames):
        dets.append(detect_neck_strip(fr))

    # Median-smooth neck angle, slant, yt, yb, neck_h over +-4 frames (0.8s) to suppress single-frame jitter
    angs = np.array([d["ang"] for d in dets], dtype=np.float32)
    slants = np.array([d["slant"] for d in dets], dtype=np.float32)
    nhs = np.array([d["neck_h"] for d in dets], dtype=np.float32)
    print(f"[lab30-vis] Raw neck_h range: {nhs.min():.1f}..{nhs.max():.1f}px (ang median={np.median(angs):.1f}, slant median={np.median(slants):.1f})", flush=True)

    # Pass 2: Score (L_px, nut_x) grid on every frame + Viterbi DP for globally smooth scale/nut!
    L_grid = np.geomspace(220.0, 1080.0, 48).astype(np.float32)  # log-spaced so zoom rate is uniform!
    xn_grid = np.arange(int(W * 0.52), int(W * 1.68), 4, dtype=np.int32)
    nL, nX = len(L_grid), len(xn_grid)

    score_mats = [score_fret_grid(d, L_grid, xn_grid) for d in dets]

    # Viterbi over (iL, iX) with bounded per-0.1s zoom/pan motion (max +-3 L-steps, +-4 X-steps per 0.1s!)
    dp = np.full((n_samples, nL, nX), -1e9, dtype=np.float32)
    back_L = np.zeros((n_samples, nL, nX), dtype=np.int16)
    back_X = np.zeros((n_samples, nL, nX), dtype=np.int16)
    dp[0] = score_mats[0]

    max_dL, max_dX = 3, 4
    for t in range(1, n_samples):
        prev = dp[t - 1]
        best_v = np.full((nL, nX), -1e9, dtype=np.float32)
        bL = np.zeros((nL, nX), dtype=np.int16)
        bX = np.zeros((nL, nX), dtype=np.int16)
        for dL in range(-max_dL, max_dL + 1):
            for dX in range(-max_dX, max_dX + 1):
                pen = 0.045 * (dL * dL) + 0.015 * (dX * dX)
                # Source slice in prev shifted by (dL, dX)
                src_L0 = max(0, -dL); src_L1 = min(nL, nL - dL)
                dst_L0 = max(0, dL);  dst_L1 = min(nL, nL + dL)
                src_X0 = max(0, -dX); src_X1 = min(nX, nX - dX)
                dst_X0 = max(0, dX);  dst_X1 = min(nX, nX + dX)
                cand = prev[src_L0:src_L1, src_X0:src_X1] - pen
                cur_dst = best_v[dst_L0:dst_L1, dst_X0:dst_X1]
                better = cand > cur_dst
                if np.any(better):
                    cur_dst[better] = cand[better]
                    # Store prev indices
                    pL_idx = np.broadcast_to(np.arange(src_L0, src_L1, dtype=np.int16)[:, None], better.shape)
                    pX_idx = np.broadcast_to(np.arange(src_X0, src_X1, dtype=np.int16)[None, :], better.shape)
                    bL[dst_L0:dst_L1, dst_X0:dst_X1][better] = pL_idx[better]
                    bX[dst_L0:dst_L1, dst_X0:dst_X1][better] = pX_idx[better]
        dp[t] = score_mats[t] + best_v
        back_L[t] = bL
        back_X[t] = bX

    # Backtrack globally optimal (L, xn) path
    path_L = np.zeros(n_samples, dtype=np.int32)
    path_X = np.zeros(n_samples, dtype=np.int32)
    flat_end = int(np.argmax(dp[-1]))
    cL, cX = divmod(flat_end, nX)
    for t in range(n_samples - 1, -1, -1):
        path_L[t] = cL
        path_X[t] = cX
        if t > 0:
            cL, cX = int(back_L[t, cL, cX]), int(back_X[t, cL, cX])

    raw_quads = np.stack([make_quad(dets[t], float(L_grid[path_L[t]]), float(xn_grid[path_X[t]])) for t in range(n_samples)], axis=0)
    # Light 5-frame Gaussian/median smoothing on quad corners
    quads = np.copy(raw_quads)
    for t in range(n_samples):
        ta, tb = max(0, t - 2), min(n_samples, t + 3)
        quads[t] = np.median(raw_quads[ta:tb], axis=0)

    # Pass 3: Canonical warp (including margin ABOVE top rail for thumb-over-6th detection!)
    # v in [-0.30 .. +1.05] => height CH_EXT = 108, fretboard itself is rows [24 .. 104] (CH=80)
    CW, CH_EXT, u_max = 420, 108, 0.58
    v_top_margin = 0.30
    v_total = 1.35
    M_ext = np.array([
        [CW / u_max, 0.0, 0.0],
        [0.0, CH_EXT / v_total, (v_top_margin / v_total) * CH_EXT],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    y_e6 = int(round((v_top_margin / v_total) * CH_EXT))      # row of E6 top rail (~24)
    y_e1 = int(round(((v_top_margin + 1.0) / v_total) * CH_EXT))  # row of e1 bottom rail (~104)

    warps = []
    for t in range(n_samples):
        _, Hi = quad_to_H(quads[t])
        warps.append(cv2.warpPerspective(frames[t], M_ext @ Hi, (CW, CH_EXT)))
    stack = np.stack(warps, axis=0)

    # Build clean empty-fretboard background (18th percentile across all 300 aligned frames!)
    bg = np.percentile(stack, 18, axis=0).astype(np.uint8)
    g_bg = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # Skin-color + foreground difference inside fretboard [y_e6..y_e1] AND thumb zone above E6 [0..y_e6+14]
    def x_to_fret(x_px: float) -> float:
        u = (x_px / CW) * u_max
        return float(-12.0 * math.log2(max(0.18, 1.0 - u)))

    x_lo = int(0.025 / u_max * CW)  # fret 0.44
    x_hi = int(0.505 / u_max * CW)  # fret 12.1

    tracks = []
    prev_fb_gray = None
    for t in range(n_samples):
        w = warps[t]
        gw = cv2.cvtColor(w, cv2.COLOR_BGR2GRAY).astype(np.float32)
        ycrcb = cv2.cvtColor(w, cv2.COLOR_BGR2YCrCb).astype(np.float32)
        cr, cb = ycrcb[:, :, 1], ycrcb[:, :, 2]
        # Warm skin probability (Peerie Willie's hand under warm indoor light)
        skin_p = np.clip((cr - 132.0) / 22.0, 0.0, 1.0) * np.clip((142.0 - cb) / 24.0, 0.0, 1.0)

        diff_l = np.maximum(0.0, gw - g_bg)
        diff_c = np.linalg.norm(w.astype(np.float32) - bg.astype(np.float32), axis=2)
        fg = (0.60 * diff_l + 0.40 * diff_c) * (0.55 + 0.45 * skin_p)
        fg = cv2.GaussianBlur(fg, (5, 5), 0)

        # Restrict to fretboard interior for hand-span detection
        fb_fg = fg[y_e6:y_e1, :]
        sub = fb_fg[:, x_lo:x_hi]
        noise = float(np.percentile(sub, 35))
        peak = float(np.percentile(sub, 98))
        flux = 0.0
        cur_fb_g = cv2.GaussianBlur(sub, (11, 11), 0)
        if prev_fb_gray is not None:
            flux = float(np.mean(np.abs(cur_fb_g - prev_fb_gray)))
        prev_fb_gray = cur_fb_g

        L_val = float(L_grid[path_L[t]])
        if peak - noise < 14.0:
            tracks.append({"t": round(times[t], 2), "site_t": round(57.0 + times[t], 2), "vis": False, "L_px": round(L_val, 1), "flux": round(flux, 2), "quad": quads[t].tolist()})
            continue

        thr = noise + 0.36 * (peak - noise)
        mask = (fb_fg > thr).astype(np.uint8)
        mask[:, :x_lo] = 0
        mask[:, x_hi:] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

        # Locate main ~3.8-fret hand cluster
        col_mass = mask.sum(axis=0).astype(np.float32)
        win = max(25, int(CW * 0.16))
        conv = np.convolve(col_mass, np.ones(win, dtype=np.float32), mode="same")
        hc = int(np.argmax(conv))
        span_px = int(CW * 0.19)
        xa_h, xb_h = max(x_lo, hc - span_px), min(x_hi, hc + span_px)

        active_cols = np.where(col_mass[xa_h:xb_h] >= (y_e1 - y_e6) * 0.22)[0] + xa_h
        if len(active_cols) < 6:
            tracks.append({"t": round(times[t], 2), "site_t": round(57.0 + times[t], 2), "vis": False, "L_px": round(L_val, 1), "flux": round(flux, 2), "quad": quads[t].tolist()})
            continue

        # 10th..90th percentile of hand columns gives clean fret span without stray edge specks
        x_f_lo = float(np.percentile(active_cols, 10))
        x_f_hi = float(np.percentile(active_cols, 90))
        x_f_mid = float(np.median(active_cols))
        f_lo = round(x_to_fret(x_f_lo), 2)
        f_hi = round(x_to_fret(x_f_hi), 2)
        f_mid = round(x_to_fret(x_f_mid), 2)

        # Thumb-over-6th detection: check skin foreground RIGHT ON & ABOVE the top rail (E6)!
        t_xa = max(x_lo, int(x_f_lo) - 22)
        t_xb = min(x_hi, int(x_f_mid) + 8)
        thumb_band = fg[max(0, y_e6 - 10) : min(CH_EXT, y_e6 + 10), t_xa:t_xb]
        thumb_col = thumb_band.mean(axis=0)
        thumb_over = False
        f_thumb = None
        if len(thumb_col) >= 5:
            t_thr = noise + 0.36 * (peak - noise)
            t_on = np.where(thumb_col > t_thr)[0] + t_xa
            if len(t_on) >= 5:
                splits = np.where(np.diff(t_on) > 4)[0] + 1
                segs = [s for s in np.split(t_on, splits) if len(s) >= 5]
                if segs:
                    tx = float(np.mean(segs[0]))
                    tf = x_to_fret(tx)
                    # Anatomical guard: thumb is on the nut side of the fingers (never >0.8 frets past f_lo!)
                    if tf <= f_lo + 0.8 and tf <= f_mid + 0.2:
                        thumb_over = True
                        f_thumb = round(tf, 2)

        tracks.append({
            "t": round(times[t], 2),
            "site_t": round(57.0 + times[t], 2),
            "vis": True,
            "L_px": round(L_val, 1),
            "f_lo": f_lo,
            "f_mid": f_mid,
            "f_hi": f_hi,
            "thumb_over": thumb_over,
            "f_thumb": f_thumb,
            "flux": round(flux, 2),
            "quad": quads[t].tolist(),
        })

    (LAB / "vision_tracks.json").write_text(json.dumps(tracks, indent=2))

    # Render 12-frame audit sheet across the entire 30s (including wide, medium, and 2.5x macro!)
    audit_ts = [1.0, 4.0, 7.0, 10.0, 13.0, 16.0, 18.5, 20.0, 21.5, 22.5, 24.5, 27.5]
    rows = []
    for at in audit_ts:
        k = int(round(at * sample_fps))
        tr = tracks[k]
        fr = frames[k].copy()
        q = np.array(tr["quad"], dtype=np.float32)
        Hc, _ = quad_to_H(q)

        # Clean minimal top-edge fret ticks ONLY (0, 2, 3, 5, 7, 9, 12)
        for fn in range(15):
            u = 1.0 - (2.0 ** (-fn / 12.0))
            pT = Hc @ np.array([u, 0.0, 1.0]); pT /= pT[2]
            pB = Hc @ np.array([u, 1.0, 1.0]); pB /= pB[2]
            dv = pB[:2] - pT[:2]
            pE = pT[:2] + (1.0 if fn == 0 else 0.24) * dv
            col = (0, 0, 255) if fn == 0 else ((0, 240, 255) if fn in (3, 5, 7, 9, 12) else (220, 200, 120))
            if -15 <= pT[0] <= W + 15:
                cv2.line(fr, (int(pT[0]), int(pT[1])), (int(pE[0]), int(pE[1])), col, 2 if fn == 0 else 1, cv2.LINE_AA)
                if fn in (0, 2, 3, 5, 7, 9, 12):
                    cv2.putText(fr, str(fn), (int(pT[0]) - 5, max(14, int(pT[1]) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)

        # Draw subtle hand fret bracket & thumb T marker if detected
        if tr["vis"]:
            u_a = 1.0 - (2.0 ** (-tr["f_lo"] / 12.0))
            u_b = 1.0 - (2.0 ** (-tr["f_hi"] / 12.0))
            pa = Hc @ np.array([u_a, 1.08, 1.0]); pa /= pa[2]
            pb = Hc @ np.array([u_b, 1.08, 1.0]); pb /= pb[2]
            cv2.line(fr, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), (80, 255, 120), 3, cv2.LINE_AA)
            if tr["thumb_over"] and tr["f_thumb"] is not None:
                u_t = 1.0 - (2.0 ** (-tr["f_thumb"] / 12.0))
                pt = Hc @ np.array([u_t, -0.05, 1.0]); pt /= pt[2]
                cv2.circle(fr, (int(pt[0]), int(pt[1])), 6, (0, 140, 255), 2, cv2.LINE_AA)
                cv2.putText(fr, f"T{tr['f_thumb']:.1f}", (int(pt[0]) + 7, int(pt[1]) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 165, 255), 1, cv2.LINE_AA)

        # Crop to neck region for crystal-clear inspection
        crop = fr[int(H * 0.24):int(H * 0.92), int(W * 0.16):W]
        left = cv2.resize(crop, (360, 200))

        # Right panel: canonical strip (with minimal top ticks) + metrics
        cw_vis = warps[k].copy()
        for fn in (0, 2, 3, 5, 7, 9, 12):
            u = 1.0 - (2.0 ** (-fn / 12.0))
            xf = int(round(u / u_max * CW))
            if 0 <= xf < CW:
                col = (0, 0, 255) if fn == 0 else (0, 240, 255)
                cv2.line(cw_vis, (xf, y_e6), (xf, y_e1 if fn == 0 else y_e6 + 14), col, 2 if fn == 0 else 1)
                cv2.putText(cw_vis, str(fn), (xf - 4, y_e6 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)
        if tr["vis"]:
            xa = int(round((1.0 - 2.0 ** (-tr["f_lo"] / 12.0)) / u_max * CW))
            xb = int(round((1.0 - 2.0 ** (-tr["f_hi"] / 12.0)) / u_max * CW))
            cv2.line(cw_vis, (xa, y_e1 - 2), (xb, y_e1 - 2), (80, 255, 120), 3)
            if tr["thumb_over"] and tr["f_thumb"] is not None:
                xt = int(round((1.0 - 2.0 ** (-tr["f_thumb"] / 12.0)) / u_max * CW))
                cv2.circle(cw_vis, (xt, y_e6), 5, (0, 140, 255), 2)

        canon_big = cv2.resize(cw_vis, (420, 140))
        hdr = np.full((60, 420, 3), (15, 19, 26), dtype=np.uint8)
        st_str = f"01:{int(57+at)-60:02d}.{int((at%1)*10)}" if 57 + at >= 60 else f"00:{int(57+at):02d}.{int((at%1)*10)}"
        t_txt = f"T@{tr['f_thumb']:.1f}" if tr.get("thumb_over") else "no-T"
        span_txt = f"frets [{tr['f_lo']:.1f}..{tr['f_hi']:.1f}] (mid {tr['f_mid']:.1f}) | {t_txt}" if tr["vis"] else "no hand"
        cv2.putText(hdr, f"site {st_str} (t={at:4.1f}s) | L={tr['L_px']:.0f}px | flux={tr['flux']:.1f}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (140, 230, 255), 1, cv2.LINE_AA)
        cv2.putText(hdr, span_txt, (8, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (120, 255, 165), 1, cv2.LINE_AA)
        right = np.vstack([hdr, canon_big])
        rows.append(np.hstack([left, right]))

    # Stack as 2 columns x 6 rows so it's compact and readable
    col1 = np.vstack(rows[:6])
    col2 = np.vstack(rows[6:])
    audit_img = np.hstack([col1, col2])
    out_img = SCRATCH / "lab_30s_frets_audit.jpg"
    cv2.imwrite(str(out_img), audit_img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

    n_vis = sum(1 for tr in tracks if tr["vis"])
    n_th = sum(1 for tr in tracks if tr.get("thumb_over"))
    print(f"[lab30-vis] Done in {time.time()-t0:.1f}s | hand tracked {n_vis}/{n_samples} | thumb-over {n_th}/{n_vis} | L_px range={min(t['L_px'] for t in tracks):.0f}..{max(t['L_px'] for t in tracks):.0f}", flush=True)
    print(f"[lab30-vis] Audit sheet: {out_img}", flush=True)


if __name__ == "__main__":
    main()
