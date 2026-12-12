"""Refine Tom Anderson (tom1 & tom2) fretboard homographies to eliminate nut tilt/offset error
and pan-in partial-nut skew, while preserving 0.000px gimbal smoothness.

Usage:
  python3 refine_tom_homog.py
Reads:
  /home/antigravity/voicing-studio/media/tom_hd_w{1,2}.mp4
  /home/antigravity/voicing-studio/data/hands/tom{1,2}.json
  /tmp/sam/tom{1,2}_board_sam.mp4
  /tmp/sam/tom{1,2}_v3_before_nutfix.json (created from tom{1,2}_v3.json on first run)
Writes:
  /tmp/sam/tom{1,2}_v3.json
  /tmp/tom_nut_fix_closeup.jpg
  /tmp/tom_nut_fix_full.jpg
"""
import os

import json, os, shutil, sys
import cv2
import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
W_NUT, W_12 = 0.067, 0.083


def uOf(f):
    return 1.0 - 2.0 ** (-f / 12.0)


def pl(u, v, wN=W_NUT, w12=W_12):
    return np.array([u, (v - 0.5) * (wN + (w12 - wN) * (u / 0.5))], dtype=np.float64)


def H_from_row(r, wN=W_NUT, w12=W_12):
    src = np.array([pl(0, 0, wN, w12), pl(0, 1, wN, w12), pl(0.5, 0, wN, w12), pl(0.5, 1, wN, w12)], dtype=np.float32)
    dst = np.array(r[:8], dtype=np.float32).reshape(4, 2)
    return cv2.getPerspectiveTransform(src, dst).astype(np.float64)


def row_from_H(H, wN=W_NUT, w12=W_12):
    pts = np.array([pl(0, 0, wN, w12), pl(0, 1, wN, w12), pl(0.5, 0, wN, w12), pl(0.5, 1, wN, w12)], dtype=np.float64)
    q = (H @ np.c_[pts, np.ones(4)].T).T
    q = q[:, :2] / q[:, 2:3]
    return q.reshape(-1).tolist()


def apply_H_uv(H, u, v, wN=W_NUT, w12=W_12):
    x, y = pl(u, v, wN, w12)
    q = H @ np.array([x, y, 1.0], dtype=np.float64)
    return q[:2] / q[2]


def poly_mask_from_json(mf_frame, shape):
    hmask = np.zeros(shape, dtype=np.uint8)
    for poly in mf_frame:
        pts = []
        x, y = poly[0], poly[1]
        pts.append([x, y])
        for j in range(2, len(poly), 2):
            x += poly[j]
            y += poly[j + 1]
            pts.append([x, y])
        cv2.fillPoly(hmask, [np.array(pts, dtype=np.int32)], 255)
    return hmask


def irls_line(x, y):
    m, b = np.polyfit(x, y, 1)
    for _ in range(8):
        r = np.abs(y - (m * x + b))
        inl = r < max(1.0, np.median(r) * 2.0)
        if inl.sum() >= 6:
            m, b = np.polyfit(x[inl], y[inl], 1)
    return float(m), float(b)


def gimbal_M(r, out_w=960, out_h=340):
    nutM = np.array([0.5 * (r[0] + r[2]), 0.5 * (r[1] + r[3])])
    f12M = np.array([0.5 * (r[4] + r[6]), 0.5 * (r[5] + r[7])])
    dx, dy = f12M[0] - nutM[0], f12M[1] - nutM[1]
    neckLen = max(40.0, np.hypot(dx, dy))
    instAng = np.arctan2(dy, dx)
    rot = (np.pi if dx < 0 else 0.0) - instAng
    while rot > np.pi:
        rot -= 2 * np.pi
    while rot < -np.pi:
        rot += 2 * np.pi
    srcX = nutM[0] + dx * 0.60
    srcY = nutM[1] + dy * 0.60
    sc = min(out_w * 0.64, out_h * 1.65) / neckLen
    c, s = np.cos(rot), np.sin(rot)
    return np.array([
        [sc * c, -sc * s, out_w * 0.5 - sc * (c * srcX - s * srcY)],
        [sc * s,  sc * c, out_h * 0.5 - sc * (s * srcX + c * srcY)],
    ], dtype=np.float64)


def map_pt(M, pt):
    return np.array([M[0, 0] * pt[0] + M[0, 1] * pt[1] + M[0, 2], M[1, 0] * pt[0] + M[1, 1] * pt[1] + M[1, 2]])


def build_gimbal_med(grays, hand_polys, p_rows, idxs, out_w=960, out_h=340):
    stack, valid = [], []
    k25 = np.ones((25, 25), np.uint8)
    for k in idxs:
        hm = cv2.dilate(poly_mask_from_json(hand_polys[k], grays[k].shape), k25)
        M = gimbal_M(p_rows[k], out_w, out_h)
        wg = cv2.warpAffine(grays[k], M, (out_w, out_h), flags=cv2.INTER_LINEAR)
        wh = cv2.warpAffine(hm, M, (out_w, out_h), flags=cv2.INTER_NEAREST)
        stack.append(wg)
        valid.append((wh == 0) & (wg > 5))
    with np.errstate(all="ignore"):
        med = np.nanmedian(np.where(np.array(valid), np.array(stack, np.float32), np.nan), axis=0)
    return np.nan_to_num(med, nan=0.0).astype(np.uint8)


def measure_gimbal_frame_stats(grays, p_rows, label=""):
    """Measure per-frame real bone nut angle & x-offset vs overlay nut in gimbaled space, plus jitter."""
    records = []
    centers = []
    ov_angles = []
    for k in range(len(p_rows)):
        r = p_rows[k]
        M = gimbal_M(r, 960, 340)
        H = H_from_row(r)
        nt = map_pt(M, apply_H_uv(H, 0.0, 0.0))
        nb = map_pt(M, apply_H_uv(H, 0.0, 1.0))
        ov_ang = float(np.degrees(np.arctan2(nb[0] - nt[0], nb[1] - nt[1])))
        ov_angles.append(ov_ang)

        # Measure real nut center & angle
        wimg = cv2.warpAffine(grays[k], M, (960, 340), flags=cv2.INTER_LINEAR)
        # Keep frame border mask (avoid black right border on pan-in)
        wvalid = cv2.warpAffine(np.ones(grays[k].shape, np.uint8) * 255, M, (960, 340), flags=cv2.INTER_NEAREST)
        y0, y1 = int(round(nt[1] + 5)), int(round(nb[1] - 5))
        xm = int(round(0.5 * (nt[0] + nb[0])))
        centers.append([0.5 * (nt[0] + nb[0]), 0.5 * (nt[1] + nb[1])])

        if 0 <= y0 < y1 <= 340 and 25 <= xm <= 935:
            patch_v = wvalid[y0:y1, xm - 22:xm + 23]
            if (patch_v == 0).sum() > 0.25 * patch_v.size:
                continue
            patch = wimg[y0:y1, xm - 22:xm + 23].astype(np.float32)
            if patch.max() > 130 and (patch.max() - np.percentile(patch, 20)) > 45:
                xs, ys = [], []
                for dy_i in range(patch.shape[0]):
                    rowp = patch[dy_i]
                    pk = rowp.max()
                    if pk < 110:
                        continue
                    p20 = np.percentile(rowp, 20)
                    thr = p20 + 0.72 * (pk - p20)
                    idx = np.where(rowp >= thr)[0]
                    if 2 <= len(idx) <= 18:
                        xs.append(xm - 22 + float(idx.mean()))
                        ys.append(y0 + dy_i)
                if len(xs) >= 12:
                    xs = np.array(xs)
                    ys = np.array(ys)
                    med_x = np.median(xs)
                    inl = np.abs(xs - med_x) < 6.0
                    if inl.sum() >= 10:
                        a, b = irls_line(ys[inl], xs[inl])
                        real_ang = float(np.degrees(np.arctan2(a, 1.0)))
                        ym = 0.5 * (nt[1] + nb[1])
                        dx = float((a * ym + b) - 0.5 * (nt[0] + nb[0]))
                        # Also check nut top & bottom x intercept difference
                        real_xt = float(a * nt[1] + b)
                        real_xb = float(a * nb[1] + b)
                        records.append((k, real_ang, ov_ang, dx, real_xt - nt[0], real_xb - nb[0]))
    arr = np.array(records)
    centers = np.array(centers)
    # Also track real f12 gimbal lock stability? Track overlay nut jitter & real nut position across consecutive unoccluded frames
    diff_ang = arr[:, 1] - arr[:, 2]
    # Frame-to-frame consecutive deltas on unoccluded frames
    consec = np.diff(arr[:, 0]) == 1
    dx_jit = float(np.std(np.diff(arr[:, 3])[consec])) if consec.any() else 0.0
    da_jit = float(np.std(np.diff(diff_ang)[consec])) if consec.any() else 0.0
    print(f"  [{label}] n={len(arr)}/{len(p_rows)} | real={np.median(arr[:,1]):+.2f}° ovly={np.median(arr[:,2]):+.2f}° "
          f"diff=(med={np.median(diff_ang):+.2f}°, p10={np.percentile(diff_ang,10):+.2f}°, p90={np.percentile(diff_ang,90):+.2f}°) "
          f"dx_med={np.median(arr[:,3]):+.2f}px | jit=(dx:{dx_jit:.2f}px, dang:{da_jit:.2f}°)")
    for seg in range(0, len(p_rows), 60):
        sub = arr[(arr[:, 0] >= seg) & (arr[:, 0] < seg + 60)]
        if len(sub):
            d = sub[:, 1] - sub[:, 2]
            print(f"    f={seg:3d}..{seg+59:3d} (n={len(sub):2d}): real={np.median(sub[:,1]):+.2f}° ovly={np.median(sub[:,2]):+.2f}° diff={np.median(d):+.2f}° dx={np.median(sub[:,3]):+.2f}px")
    # Check pan-in ovly angles f=0..18
    early_err = max(abs(ov_angles[k] - np.median(ov_angles[25:45])) for k in range(min(20, len(ov_angles))))
    print(f"    f=0..18 ovly max deviation from f=25..45 med: {early_err:.2f}° (f=0={ov_angles[0]:+.2f}°, f=5={ov_angles[min(5,len(ov_angles)-1)]:+.2f}°)")
    return arr, ov_angles


def measure_frets_on_med(med, r_ref, label=""):
    M = gimbal_M(r_ref, 960, 340)
    H = H_from_row(r_ref)
    ferrs, tdiffs = [], []
    for f in range(0, 17):
        u = uOf(f)
        pt_t = map_pt(M, apply_H_uv(H, u, 0.0))
        pt_b = map_pt(M, apply_H_uv(H, u, 1.0))
        ov_ang = np.degrees(np.arctan2(pt_b[0] - pt_t[0], pt_b[1] - pt_t[1]))
        y0 = int(round(pt_t[1] + 0.14 * (pt_b[1] - pt_t[1])))
        y1 = int(round(pt_t[1] + 0.86 * (pt_b[1] - pt_t[1])))
        win = 14 if f == 0 else 8
        xs, ys = [], []
        for y in range(max(0, y0), min(340, y1 + 1)):
            frac = (y - pt_t[1]) / max(1e-6, pt_b[1] - pt_t[1])
            xi = int(round(pt_t[0] + frac * (pt_b[0] - pt_t[0])))
            if xi - win < 0 or xi + win + 1 > 960:
                continue
            row = med[y, xi - win:xi + win + 1].astype(np.float32)
            if f == 0:
                p20 = np.percentile(row, 20)
                thr = p20 + 0.72 * (row.max() - p20)
                idx = np.where(row >= thr)[0]
                if 2 <= len(idx) <= 16:
                    xs.append(xi - win + float(idx.mean()))
                    ys.append(y)
            else:
                k = int(np.argmax(row))
                if 0 < k < len(row) - 1:
                    d = 0.5 * (row[k - 1] - row[k + 1]) / (row[k - 1] - 2 * row[k] + row[k + 1] + 1e-6)
                    xs.append(xi - win + k + float(np.clip(d, -0.5, 0.5)))
                    ys.append(y)
        if len(xs) >= 10:
            a, b = irls_line(np.array(ys), np.array(xs))
            real_ang = np.degrees(np.arctan2(a, 1.0))
            dx_t = (a * pt_t[1] + b) - pt_t[0]
            dx_b = (a * pt_b[1] + b) - pt_b[0]
            dx_m = 0.5 * (dx_t + dx_b)
            if f >= 1:
                ferrs.append(abs(dx_m))
                tdiffs.append(abs(real_ang - ov_ang))
            else:
                print(f"    [{label}] med nut: real={real_ang:+.2f}° ovly={ov_ang:+.2f}° diff={real_ang-ov_ang:+.2f}° dx={dx_m:+.2f}px")
    print(f"    [{label}] med frets 1..16: med_|dx|={np.median(ferrs):.2f}px (max={np.max(ferrs):.2f}px), med_|dtilt|={np.median(tdiffs):.2f}°")
    return ferrs, tdiffs


def stage1_huber_calibration(tag, grays, hand_polys, p_old):
    n = len(grays)
    S = 2000.0
    u_min, u_max = -0.035, 0.68
    y_min, y_max = -0.085, 0.085
    W_c, H_c = int((u_max - u_min) * S), int((y_max - y_min) * S)
    M_c2p = np.array([[1.0 / S, 0, u_min], [0, 1.0 / S, y_min], [0, 0, 1.0]], dtype=np.float64)

    lo_f = 120 if tag == "tom1" else 30
    hi_f = n - 25
    idxs = np.linspace(lo_f, hi_f, 70).astype(int)
    k25 = np.ones((25, 25), np.uint8)
    stack, valid = [], []
    for k in idxs:
        hm = cv2.dilate(poly_mask_from_json(hand_polys[k], grays[k].shape), k25)
        H = H_from_row(p_old[k])
        M_img2c = np.linalg.inv(H @ M_c2p)
        wg = cv2.warpPerspective(grays[k], M_img2c, (W_c, H_c), flags=cv2.INTER_LINEAR)
        wh = cv2.warpPerspective(hm, M_img2c, (W_c, H_c), flags=cv2.INTER_NEAREST)
        stack.append(wg)
        valid.append((wh == 0) & (wg > 5))
    with np.errstate(all="ignore"):
        med = np.nanmedian(np.where(np.array(valid), np.array(stack, np.float32), np.nan), axis=0)
    med = np.nan_to_num(med, nan=0.0).astype(np.float32)

    # Inner rails v=0,1 across u in [0.015, 0.60] avoiding frets
    xs_r, yt_r, yb_r = [], [], []
    yc = int((-y_min) * S)
    for u in np.linspace(0.015, 0.60, 100):
        cx = int(round((u - u_min) * S))
        if any(abs(u - uOf(f)) < 0.004 for f in range(1, 18)):
            continue
        col = med[:, cx - 2:cx + 3].mean(axis=1)
        wu = W_NUT + (W_12 - W_NUT) * (u / 0.5)
        y_nom_t = int(round((-0.5 * wu - y_min) * S))
        y_nom_b = int(round((+0.5 * wu - y_min) * S))
        wood = float(np.median(col[yc - 35:yc + 36]))
        tp = y_nom_t - 25 + int(np.argmax(col[y_nom_t - 25:y_nom_t + 6]))
        bp = y_nom_b - 5 + int(np.argmax(col[y_nom_b - 5:y_nom_b + 26]))
        ht = 0.5 * (col[tp] + wood)
        hb = 0.5 * (col[bp] + wood)
        it = next((y + (col[y] - ht) / max(1e-6, col[y] - col[y + 1]) for y in range(tp, yc) if col[y] >= ht and col[y + 1] < ht), None)
        ib = next((y - (col[y] - hb) / max(1e-6, col[y] - col[y - 1]) for y in range(bp, yc, -1) if col[y] >= hb and col[y - 1] < hb), None)
        if it is not None and ib is not None:
            xs_r.append(cx)
            yt_r.append(it)
            yb_r.append(ib)
    mt, bt_ = irls_line(np.array(xs_r), np.array(yt_r))
    mb, bb_ = irls_line(np.array(xs_r), np.array(yb_r))

    # Measure nut bright-core centerline
    cx0 = (0.0 - u_min) * S
    y0_r = mt * cx0 + bt_
    y1_r = mb * cx0 + bb_
    ys, xs = [], []
    for frac in np.linspace(0.12, 0.88, 28):
        y = int(round(y0_r + frac * (y1_r - y0_r)))
        row = med[y - 1:y + 2, int(round(cx0)) - 24:int(round(cx0)) + 25].mean(axis=0)
        pk = float(row.max())
        wood = float(np.median(med[y - 1:y + 2, int(round(cx0)) + 25:int(round(cx0)) + 70]))
        if pk - wood < 25:
            continue
        thr = wood + 0.65 * (pk - wood)
        idx = np.where(row >= thr)[0]
        if 3 <= len(idx) <= 30:
            xs.append(int(round(cx0)) - 24 + float(idx.mean()))
            ys.append(y)
    a_n, b_n = irls_line(np.array(ys), np.array(xs))
    xt_n = (a_n * bt_ + b_n) / (1.0 - a_n * mt)
    yt_n = mt * xt_n + bt_
    xb_n = (a_n * bb_ + b_n) / (1.0 - a_n * mb)
    yb_n = mb * xb_n + bb_
    nut_t_tgt = [xt_n / S + u_min, yt_n / S + y_min]
    nut_b_tgt = [xb_n / S + u_min, yb_n / S + y_min]

    # Measure frets 1..16
    med_hp = med - cv2.GaussianBlur(med, (25, 1), 6.0)
    fret_meas = []
    for f in range(1, 17):
        u = uOf(f)
        cx0 = (u - u_min) * S
        y0_r = mt * cx0 + bt_
        y1_r = mb * cx0 + bb_
        ys, xs = [], []
        for frac in np.linspace(0.12, 0.88, 28):
            y = int(round(y0_r + frac * (y1_r - y0_r)))
            row_hp = med_hp[y - 1:y + 2, int(round(cx0)) - 10:int(round(cx0)) + 11].mean(axis=0)
            k = int(np.argmax(row_hp))
            if 0 < k < len(row_hp) - 1 and row_hp[k] > 4.0:
                d = 0.5 * (row_hp[k - 1] - row_hp[k + 1]) / (row_hp[k - 1] - 2 * row_hp[k] + row_hp[k + 1] + 1e-6)
                xs.append(int(round(cx0)) - 10 + k + float(np.clip(d, -0.5, 0.5)))
                ys.append(y)
        if len(xs) >= 14:
            a, b = irls_line(np.array(ys), np.array(xs))
            res_px = float(np.median(np.abs(np.array(xs) - (a * np.array(ys) + b))))
            if res_px < 1.5:
                xt = (a * bt_ + b) / (1.0 - a * mt)
                yt_i = mt * xt + bt_
                xb = (a * bb_ + b) / (1.0 - a * mb)
                yb_i = mb * xb + bb_
                fret_meas.append((f, u, [xt / S + u_min, yt_i / S + y_min], [xb / S + u_min, yb_i / S + y_min]))

    def residuals(params):
        H = np.array([
            [1 + params[0], params[1], params[2]],
            [params[3], 1 + params[4], params[5]],
            [params[6], params[7], 1.0],
        ], dtype=np.float64)
        u_nc = params[8]
        errs = []
        for v, tgt in [(0.0, nut_t_tgt), (1.0, nut_b_tgt)]:
            x0, y0 = pl(u_nc, v)
            q = H @ np.array([x0, y0, 1.0])
            q = q[:2] / q[2]
            errs.extend([3.0 * (q[0] - tgt[0]) * S, 3.0 * (q[1] - tgt[1]) * S])
        for f, u, pt_t, pt_b in fret_meas:
            for v, tgt in [(0.0, pt_t), (1.0, pt_b)]:
                x0, y0 = pl(u, v)
                q = H @ np.array([x0, y0, 1.0])
                q = q[:2] / q[2]
                errs.extend([(q[0] - tgt[0]) * S, (q[1] - tgt[1]) * S])
        return np.array(errs)

    x_init = np.zeros(9)
    x_init[8] = -0.004
    opt = least_squares(
        residuals, x_init, loss="soft_l1", f_scale=1.5,
        bounds=([-0.2] * 8 + [-0.0058], [0.2] * 8 + [-0.0020]),
    )
    pr = opt.x
    H_corr = np.array([
        [1 + pr[0], pr[1], pr[2]],
        [pr[3], 1 + pr[4], pr[5]],
        [pr[6], pr[7], 1.0],
    ], dtype=np.float64)
    u_nc = float(pr[8])

    H_s1 = [H_from_row(r) @ H_corr for r in p_old]
    p_s1 = [row_from_H(H) + [float(p_old[k][8])] for k, H in enumerate(H_s1)]
    print(f"Stage 1 {tag}: u_nut_c={u_nc:+.5f}, frets_used={len(fret_meas)}, opt_cost={opt.cost:.2f}")
    return p_s1, H_s1, u_nc


def stage2_ecc_refine(tag, grays, hand_polys, board_masks, p_s1, H_s1):
    n = len(grays)
    Hh, W = grays[0].shape
    S = 1600.0
    X0, X1, Y0, Y1 = -0.035, float(uOf(20.8)), -0.085, 0.085
    CW, CH = int((X1 - X0) * S), int((Y1 - Y0) * S)
    A = np.array([[S, 0, -X0 * S], [0, S, -Y0 * S], [0, 0, 1]], dtype=np.float64)
    Ai = np.linalg.inv(A)

    frames = [cv2.GaussianBlur(g.astype(np.float32), (5, 5), 1.0) for g in grays]
    frames2 = [cv2.resize(im, (W // 2, Hh // 2), interpolation=cv2.INTER_AREA) for im in frames]

    k19 = np.ones((19, 19), np.uint8)
    k11 = np.ones((11, 11), np.uint8)
    vis_masks = []
    valid_px = []
    for k in range(n):
        hm = poly_mask_from_json(hand_polys[k], (Hh, W)) > 127
        bm = board_masks[k]
        if hm.mean() > 0.45:
            hm = np.zeros((Hh, W), bool)
        hd = cv2.dilate(hm.astype(np.uint8), k11)
        g_ok = cv2.erode((grays[k] > 10).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        valid_px.append(g_ok)
        if bm.mean() > 0.45:
            vis = ((hd == 0) & g_ok).astype(np.uint8)
        else:
            bd = cv2.dilate(bm.astype(np.uint8), k19)
            vis = ((bd > 0) & (hd == 0) & g_ok).astype(np.uint8)
        vis_masks.append(vis)

    # Identify partial-nut / edge frames vs fully visible frames
    is_partial = []
    for k in range(n):
        r = p_s1[k]
        ntx, nty, nbx, nby = r[0], r[1], r[2], r[3]
        mx, my = int(round(0.5 * (ntx + nbx))), int(round(0.5 * (nty + nby)))
        near_edge = (ntx > W - 24 or nbx > W - 24 or ntx < 24 or nbx < 24 or nty < 8 or nby < 8 or nty > Hh - 8 or nby > Hh - 8)
        dark_nut = True
        if 4 <= mx < W - 4 and 4 <= my < Hh - 4:
            dark_nut = float(grays[k][my - 4:my + 5, mx - 4:mx + 5].mean()) < 15.0
        is_partial.append(bool(near_edge or dark_nut))

    # Build T_clean from H_s1 over fully on-screen frames f >= 25
    full_idx = [k for k in range(25, n) if not is_partial[k]]
    sample_idx = full_idx[::max(1, len(full_idx) // 110)]
    stack = []
    for k in sample_idx:
        Wc = H_s1[k] @ Ai
        r_im = cv2.warpPerspective(frames[k], Wc, (CW, CH), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        vm = cv2.warpPerspective(vis_masks[k], Wc, (CW, CH), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
        ones = cv2.warpPerspective(valid_px[k].astype(np.uint8), Wc, (CW, CH), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
        r_im[(vm == 0) | (ones == 0)] = np.nan
        stack.append(r_im)
    with np.errstate(all="ignore"):
        T_clean = np.nanmedian(np.stack(stack), axis=0)
    fill_val = float(np.nanmean(T_clean))
    for y in range(CH):
        row = T_clean[y]
        good = ~np.isnan(row)
        if good.any() and not good.all():
            xs = np.arange(CW)
            T_clean[y] = np.interp(xs, xs[good], row[good])
    T_clean = np.where(np.isnan(T_clean), fill_val, T_clean).astype(np.float32)
    T2 = cv2.resize(T_clean, (CW // 2, CH // 2), interpolation=cv2.INTER_AREA)

    # tmask explicitly covers nut (-0.020) and both bindings (1.28x halfw)
    yy, xx = np.mgrid[0:CH, 0:CW]
    Xc = xx / S + X0
    Yc = yy / S + Y0
    halfw = 0.5 * (W_NUT + (W_12 - W_NUT) * (Xc / 0.5))
    tmask = ((np.abs(Yc) < halfw * 1.28) & (Xc > -0.020) & (Xc < uOf(19.5))).astype(np.uint8)

    D2 = np.diag([0.50, 0.50, 1.0])
    D2i = np.linalg.inv(D2)
    crit2 = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 2e-4)
    crit1 = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 1e-4)

    def max_corner_diff(Wa, Wb):
        ca = np.array(row_from_H(Wa @ A)).reshape(4, 2)
        cb = np.array(row_from_H(Wb @ A)).reshape(4, 2)
        return float(np.abs(ca - cb).max())

    W_out = [None] * n
    cc_out = [0.0] * n

    # Pass A: Full 8-DOF ECC on all fully-visible frames
    prev_good = None
    for k in range(n):
        if is_partial[k]:
            continue
        Wc0 = H_s1[k] @ Ai
        Wc0 /= Wc0[2, 2]
        inits = [Wc0]
        if prev_good is not None and max_corner_diff(prev_good, Wc0) < 25.0:
            inits.append(prev_good)
        best = (-1.0, None)
        for init in inits:
            Wc = init.copy()
            vis = vis_masks[k]
            try:
                bm2 = cv2.warpPerspective(tmask, Wc, (W, Hh), flags=cv2.INTER_NEAREST)
                m2 = cv2.resize(((bm2 > 0) & (vis > 0)).astype(np.uint8), (W // 2, Hh // 2), interpolation=cv2.INTER_NEAREST)
                if m2.sum() > 250:
                    cc2, W2 = cv2.findTransformECC(T2, frames2[k], (D2 @ Wc @ D2i).astype(np.float32), cv2.MOTION_HOMOGRAPHY, crit2, m2, 3)
                    Wc2 = D2i @ W2.astype(np.float64) @ D2
                    Wc2 /= Wc2[2, 2]
                    if max_corner_diff(Wc2, Wc0) < 25.0:
                        Wc = Wc2
                bm1 = cv2.warpPerspective(tmask, Wc, (W, Hh), flags=cv2.INTER_NEAREST)
                m1 = ((bm1 > 0) & (vis > 0)).astype(np.uint8)
                if m1.sum() > 800:
                    cc1, W1 = cv2.findTransformECC(T_clean, frames[k], Wc.astype(np.float32), cv2.MOTION_HOMOGRAPHY, crit1, m1, 3)
                    Wr = W1.astype(np.float64)
                    Wr /= Wr[2, 2]
                    if cc1 >= 0.55 and max_corner_diff(Wr, Wc0) < 25.0 and cc1 > best[0]:
                        best = (float(cc1), Wr)
            except cv2.error:
                pass
            if best[1] is not None and best[0] >= 0.78:
                break
        if best[1] is not None:
            W_out[k] = best[1]
            cc_out[k] = best[0]
            prev_good = best[1]
        else:
            W_out[k] = Wc0
            cc_out[k] = float(p_s1[k][8])

    # Pass B: Partial-nut frames -> 6-DOF affine ECC anchored to nearest clean full-nut reference frame
    full_ok_indices = [k for k in range(n) if not is_partial[k] and W_out[k] is not None and cc_out[k] >= 0.65]
    n_partial = sum(is_partial)
    for k in range(n):
        if not is_partial[k]:
            continue
        k_ref = min(full_ok_indices, key=lambda j: abs(j - k))
        H_ref = W_out[k_ref]
        Wc0 = H_s1[k] @ Ai
        Wc0 /= Wc0[2, 2]
        pts_ref = np.array([[(uOf(f) - X0) * S, (v - 0.5) * (W_NUT + (W_12 - W_NUT) * (uOf(f) / 0.5)) * S - Y0 * S]
                            for f in (3, 7, 12) for v in (0.1, 0.9)], dtype=np.float32)[None]
        p_ref_img = cv2.perspectiveTransform(pts_ref, H_ref)[0]
        p_k_img = cv2.perspectiveTransform(pts_ref, Wc0)[0]
        M_init, _ = cv2.estimateAffinePartial2D(p_ref_img, p_k_img)
        if M_init is None:
            M_init = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float64)

        T_ref_img = cv2.warpPerspective(T_clean, H_ref, (W, Hh), flags=cv2.INTER_LINEAR)
        T_ref_mask = cv2.warpPerspective(tmask, H_ref, (W, Hh), flags=cv2.INTER_NEAREST) > 0
        T_ref_img2 = cv2.resize(T_ref_img, (W // 2, Hh // 2), interpolation=cv2.INTER_AREA)

        vis = vis_masks[k]
        M_cur = M_init.astype(np.float64)
        try:
            tm2 = cv2.warpAffine(T_ref_mask.astype(np.uint8), M_cur, (W, Hh), flags=cv2.INTER_NEAREST)
            m2 = cv2.resize(((tm2 > 0) & (vis > 0)).astype(np.uint8), (W // 2, Hh // 2), interpolation=cv2.INTER_NEAREST)
            if m2.sum() > 250:
                M2_init = M_cur.copy()
                M2_init[:, 2] *= 0.5
                cc2, M2 = cv2.findTransformECC(T_ref_img2, frames2[k], M2_init.astype(np.float32), cv2.MOTION_AFFINE, crit2, m2, 3)
                M_cand = M2.astype(np.float64)
                M_cand[:, 2] *= 2.0
                tm1 = cv2.warpAffine(T_ref_mask.astype(np.uint8), M_cand, (W, Hh), flags=cv2.INTER_NEAREST)
                m1 = ((tm1 > 0) & (vis > 0)).astype(np.uint8)
                if m1.sum() > 800:
                    cc1, M1 = cv2.findTransformECC(T_ref_img, frames[k], M_cand.astype(np.float32), cv2.MOTION_AFFINE, crit1, m1, 3)
                    M_fin = M1.astype(np.float64)
                    Wr_aff = np.vstack([M_fin, [0.0, 0.0, 1.0]]) @ H_ref
                    Wr_aff /= Wr_aff[2, 2]
                    if cc1 >= 0.55 and max_corner_diff(Wr_aff, Wc0) < 25.0:
                        W_out[k] = Wr_aff
                        cc_out[k] = float(cc1)
        except cv2.error:
            pass
        if W_out[k] is None:
            Wr_fb = np.vstack([M_init, [0.0, 0.0, 1.0]]) @ H_ref
            W_out[k] = Wr_fb / Wr_fb[2, 2]
            cc_out[k] = 0.65

    p_s2 = [row_from_H(W_out[k] @ A) + [round(float(cc_out[k]), 3)] for k in range(n)]
    print(f"Stage 2 {tag}: partial_frames={n_partial}, median_cc={np.median(cc_out):.3f}, min_cc={np.min(cc_out):.3f}")
    return p_s2, is_partial


def stage2b_nut_shear_lock(tag, grays, p_s2, is_partial):
    """If any temporal segment still has nut tilt error > 0.65° (e.g. hand covering low frets during ECC),
    apply a smooth rolling-median (win=25) symmetric shear correction ONLY to nut top/bottom endpoints along the neck axis,
    leaving nutMid/f12Mid/rot/scale/position completely unchanged (0.000px gimbal impact!)."""
    arr, ov_angs = measure_gimbal_frame_stats(grays, p_s2, label=f"{tag} Stage2 before-2b")
    med_diff = float(np.median(arr[:, 1] - arr[:, 2]))
    seg_max = 0.0
    for seg in range(0, len(p_s2), 60):
        sub = arr[(arr[:, 0] >= seg) & (arr[:, 0] < seg + 60)]
        if len(sub) >= 5:
            seg_max = max(seg_max, abs(float(np.median(sub[:, 1] - sub[:, 2]))))

    if abs(med_diff) < 0.45 and seg_max < 0.85:
        print(f"Stage 2b {tag}: already within target (med_diff={med_diff:+.2f}°, seg_max={seg_max:.2f}°) -> no extra nut shear needed.")
        return p_s2

    print(f"Stage 2b {tag}: applying smooth rolling-median nut-tilt residual lock (med_diff={med_diff:+.2f}°, seg_max={seg_max:.2f}°)")
    n = len(p_s2)
    # Use symmetric tilt shear delta = (real_xt - real_xb) - (nt_x - nb_x) = row[4] - row[5]
    # Splitting +/- 0.5*delta leaves nutMid (and all gimbal params) 100% invariant!
    shear_raw = np.full(n, np.nan)
    for row in arr:
        k = int(row[0])
        if abs(row[1] - row[2]) < 5.0:
            shear_raw[k] = row[4] - row[5]

    idx = np.arange(n)
    good = ~np.isnan(shear_raw)
    shear_i = np.interp(idx, idx[good], shear_raw[good])

    out = np.empty_like(shear_i)
    for k in range(n):
        out[k] = np.median(shear_i[max(0, k - 12):min(n, k + 13)])
    shear_s = np.convolve(np.pad(out, 2, mode="edge"), np.ones(5) / 5.0, mode="valid")

    p_s2b = []
    for k in range(n):
        r = list(p_s2[k])
        M = gimbal_M(r, 960, 340)
        sc = np.hypot(M[0, 0], M[0, 1])
        c, s = M[0, 0] / sc, M[1, 0] / sc
        ex_t = 0.5 * shear_s[k]
        ex_b = -0.5 * shear_s[k]
        r[0] += ex_t * c / sc
        r[1] += ex_t * (-s) / sc
        r[2] += ex_b * c / sc
        r[3] += ex_b * (-s) / sc
        p_s2b.append(r)
    return p_s2b


def draw_comparison_sheets(results):
    rows_close = []
    rows_full = []
    specs = {
        "tom1": [5, 30, 80, 150, 250, 380, 460],
        "tom2": [4, 25, 70, 130, 180, 220, 260],
    }
    for tag in ("tom1", "tom2"):
        res = results[tag]
        grays = res["grays"]
        bfrs = res["bgrs"]
        p_old = res["p_old"]
        p_new = res["p_new"]
        for mode_lbl, p_use in [("BEFORE", p_old), ("AFTER", p_new)]:
            tiles = []
            for k in specs[tag]:
                r = p_use[k]
                M = gimbal_M(r, 960, 340)
                wimg = cv2.warpAffine(bfrs[k], M, (960, 340), flags=cv2.INTER_LINEAR)
                H = H_from_row(r)
                for v, col in [(0.0, (255, 0, 255)), (1.0, (255, 0, 255)), (-0.064, (255, 255, 0)), (1.062, (255, 255, 0))]:
                    p0 = map_pt(M, apply_H_uv(H, -0.0105, v))
                    p1 = map_pt(M, apply_H_uv(H, 0.25, v))
                    cv2.line(wimg, tuple(p0.astype(int)), tuple(p1.astype(int)), col, 1)
                npts = np.array([map_pt(M, apply_H_uv(H, u, v)) for u, v in [(-0.0100, -0.064), (0.0012, -0.064), (0.0012, 1.062), (-0.0100, 1.062)]], dtype=np.int32)
                cv2.polylines(wimg, [npts], True, (0, 255, 255), 1)
                for f, col in [(0, (0, 0, 255)), (1, (0, 255, 0)), (2, (0, 255, 0))]:
                    a = map_pt(M, apply_H_uv(H, uOf(f), 0.0))
                    b = map_pt(M, apply_H_uv(H, uOf(f), 1.0))
                    cv2.line(wimg, tuple(a.astype(int)), tuple(b.astype(int)), col, 1)
                nt = map_pt(M, apply_H_uv(H, 0.0, 0.5))
                cx, cy = int(nt[0]), int(nt[1])
                crop = wimg[max(0, cy - 65):min(340, cy + 65), max(0, cx - 140):min(960, cx + 45)]
                crop = cv2.resize(crop, (260, 185), interpolation=cv2.INTER_NEAREST)
                tcol = (80, 180, 255) if mode_lbl == "BEFORE" else (80, 255, 140)
                cv2.putText(crop, f"{tag} {mode_lbl} f={k}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.52, tcol, 1, cv2.LINE_AA)
                tiles.append(crop)
            rows_close.append(np.hstack(tiles))

        # Full neck unobstructed median AFTER
        med_after = res["med_after"]
        vis = cv2.cvtColor(med_after, cv2.COLOR_GRAY2BGR)
        r = p_new[len(p_new) // 2]
        M = gimbal_M(r, 960, 340)
        H = H_from_row(r)
        for v, col in [(0.0, (255, 0, 255)), (1.0, (255, 0, 255)), (-0.064, (255, 255, 0)), (1.062, (255, 255, 0))]:
            p0 = map_pt(M, apply_H_uv(H, -0.0105, v))
            p1 = map_pt(M, apply_H_uv(H, uOf(19), v))
            cv2.line(vis, tuple(p0.astype(int)), tuple(p1.astype(int)), col, 1)
        for f in range(0, 17):
            a = map_pt(M, apply_H_uv(H, uOf(f), 0.0))
            b = map_pt(M, apply_H_uv(H, uOf(f), 1.0))
            col = (0, 0, 255) if f in (0, 12) else (0, 255, 0)
            cv2.line(vis, tuple(a.astype(int)), tuple(b.astype(int)), col, 1)
        strip = vis[75:265, 30:930]
        cv2.putText(strip, f"{tag} AFTER REFINE (frets 0..16, bindings v=-0.064..1.062)", (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (80, 255, 140), 1, cv2.LINE_AA)
        rows_full.append(strip)

    cv2.imwrite("/tmp/tom_nut_fix_closeup.jpg", np.vstack(rows_close), [cv2.IMWRITE_JPEG_QUALITY, 93])
    cv2.imwrite("/tmp/tom_nut_fix_full.jpg", np.vstack(rows_full), [cv2.IMWRITE_JPEG_QUALITY, 93])
    print("Saved /tmp/tom_nut_fix_closeup.jpg and /tmp/tom_nut_fix_full.jpg")


def main():
    results = {}
    for ci, tag in [(0, "tom1"), (1, "tom2")]:
        print(f"\n==================== {tag.upper()} ====================")
        vpath = f"{REPO}/media/tom_hd_w{ci + 1}.mp4"
        v3_path = f"/tmp/sam/{tag}_v3.json"
        bak_path = f"/tmp/sam/{tag}_v3_before_nutfix.json"
        if not os.path.exists(bak_path):
            shutil.copy2(v3_path, bak_path)
        v3_data = json.load(open(bak_path))
        p_old = v3_data["p"]

        hand_polys = json.load(open(f"{REPO}/data/hands/{tag}.json"))["f"]
        bcap = cv2.VideoCapture(f"/tmp/sam/{tag}_board_sam.mp4")
        vcap = cv2.VideoCapture(vpath)
        bgrs, grays, board_masks = [], [], []
        while True:
            ok, fr = vcap.read()
            if not ok:
                break
            okb, bm = bcap.read()
            bgrs.append(fr)
            grays.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
            board_masks.append((cv2.cvtColor(bm, cv2.COLOR_BGR2GRAY) > 127) if okb else np.ones(fr.shape[:2], bool))
        vcap.release()
        bcap.release()
        assert len(grays) == len(p_old), f"{tag}: len mismatch {len(grays)} vs {len(p_old)}"

        # Baseline diagnostics
        print("--- BASELINE ---")
        n = len(grays)
        idxs_med = np.linspace(25, n - 20, 60).astype(int)
        med_old = build_gimbal_med(grays, hand_polys, p_old, idxs_med)
        measure_gimbal_frame_stats(grays, p_old, label=f"{tag} BEFORE")
        measure_frets_on_med(med_old, p_old[n // 2], label=f"{tag} BEFORE")

        # Stage 1
        p_s1, H_s1, u_nc = stage1_huber_calibration(tag, grays, hand_polys, p_old)

        # Stage 2
        p_s2, is_partial = stage2_ecc_refine(tag, grays, hand_polys, board_masks, p_s1, H_s1)

        # Stage 2b
        p_new = stage2b_nut_shear_lock(tag, grays, p_s2, is_partial)

        # Final diagnostics
        print("--- AFTER REFINEMENT ---")
        med_after = build_gimbal_med(grays, hand_polys, p_new, idxs_med)
        measure_gimbal_frame_stats(grays, p_new, label=f"{tag} AFTER")
        measure_frets_on_med(med_after, p_new[n // 2], label=f"{tag} AFTER")

        # Save updated v3 json
        out_json = {
            "fps": v3_data.get("fps", 30.0),
            "p": p_new,
            "acc": v3_data.get("acc", [True] * n),
            "cc": [round(float(r[8]), 4) for r in p_new],
        }
        with open(v3_path, "w") as f:
            json.dump(out_json, f)
        print(f"Wrote updated {v3_path}")

        results[tag] = {
            "grays": grays,
            "bgrs": bgrs,
            "p_old": p_old,
            "p_new": p_new,
            "med_after": med_after,
        }

    draw_comparison_sheets(results)


if __name__ == "__main__":
    main()
